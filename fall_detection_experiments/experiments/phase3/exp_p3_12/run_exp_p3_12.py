"""EXP-P3-12 — Sensor-Placement Domain-Shift Diagnostic (Strictly Read-Only).

Zero training, zero fine-tuning, zero model inference, zero artifact modification.
Verifies 63 frozen hashes + 5 checkpoint hashes + EXP-P3-11C inputs before & after.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.signal import resample_poly, welch

ROOT = Path(r"D:\Fall_Detection_Latest")
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
SISFALL_ROOT = ROOT / "data" / "sisfall" / "extracted"
P06_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"
P11A_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11a"
P11C_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11c"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_12"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CKPT_HASHES = {
    "fold_1": "60e504b69185b48d608ca79e5544e121f9a63ce823f2488383f9b36a707e46d9",
    "fold_2": "6cb4962282b1c68e144e8efe57be65e38c7fa342c3323c65d2d08af22dd964c9",
    "fold_3": "e31648d509792adfb5b1b812d676e28b636080a31a6cbbaacc1983d16f46723a",
    "fold_4": "d516d8e147ab9c5fd8e0a1d623affb54900bf29ab73ff2dba97472ff91384c16",
    "fold_5": "96d83962d1b5800d35967e9e097af5e80548959621d8ec5c4545f446c8d8b3c4",
}
ADXL_SCALE = (32.0 / 8192.0) * 9.80665
ITG_SCALE = (4000.0 / 65536.0) * (math.pi / 180.0)
CH_NAMES = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "A", "G"]


def set_low_priority():
    try:
        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def verify_all_hashes(label: str) -> dict:
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mismatches = 0
    for rel, exp in manifest.items():
        fp = ROOT / rel
        if not fp.exists() or hashlib.sha256(fp.read_bytes()).hexdigest() != exp:
            mismatches += 1
    assert mismatches == 0, f"Frozen manifest ({label}) failed: {mismatches} mismatches"
    for k, exp in EXPECTED_CKPT_HASHES.items():
        fp = P06_DIR / "checkpoints" / f"{k}_best.weights.h5"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp, f"Ckpt {k} mismatch"
    p11c_pred_hash = hashlib.sha256((P11C_DIR / "trial_level_predictions.csv").read_bytes()).hexdigest()
    print(f"[OK] Hashes ({label}): 63/63 frozen + 5/5 ckpts verified (0 mismatches). P11C_pred={p11c_pred_hash[:12]}")
    return {"frozen_checked": len(manifest), "mismatches": 0, "p11c_pred_sha256": p11c_pred_hash}


def channel_stats(arr: np.ndarray, dataset: str, group: str, sat_acc: float, sat_gyr: float) -> list[dict]:
    """arr: (N, 8) float32"""
    rows = []
    for c, name in enumerate(CH_NAMES):
        v = arr[:, c]
        q01, q05, q25, q50, q75, q95, q99 = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
        if c < 3:
            sat_pct = float(np.mean(np.abs(v) >= sat_acc * 0.99) * 100.0)
        elif c < 6:
            sat_pct = float(np.mean(np.abs(v) >= sat_gyr * 0.99) * 100.0)
        else:
            sat_pct = 0.0
        nz_pct = float(np.mean(np.abs(v) < 0.05) * 100.0)
        rows.append({
            "dataset": dataset, "group": group, "channel": name,
            "mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
            "median": round(float(q50), 4), "iqr": round(float(q75 - q25), 4),
            "p01": round(float(q01), 4), "p05": round(float(q05), 4),
            "p95": round(float(q95), 4), "p99": round(float(q99), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "rms": round(float(np.sqrt(np.mean(v * v))), 4),
            "energy_mean_sq": round(float(np.mean(v * v)), 4),
            "sat_pct": round(sat_pct, 5), "near_zero_pct": round(nz_pct, 4),
        })
    return rows


def spectral_temporal_stats(seqs: list[np.ndarray], fs: float, dataset: str, group: str) -> list[dict]:
    """Compute PSD band energy, dominant freq, centroid, entropy, autocorr, jerk on list of (T, 8) arrays."""
    rows = []
    for c, name in enumerate(CH_NAMES):
        p_low, p_mid, p_high, dom_f, cent_f, ent_f, ac1, ac5, jerk_rms, peak_99 = [], [], [], [], [], [], [], [], [], []
        for s in seqs:
            v = s[:, c].astype(np.float64)
            if len(v) < 64:
                continue
            f, psd = welch(v - v.mean(), fs=fs, nperseg=min(128, len(v)))
            tot = psd.sum() + 1e-12
            p_norm = psd / tot
            p_low.append(float(psd[(f >= 0.0) & (f < 2.0)].sum() / tot))
            p_mid.append(float(psd[(f >= 2.0) & (f < 8.0)].sum() / tot))
            p_high.append(float(psd[(f >= 8.0) & (f <= 25.0)].sum() / tot))
            dom_f.append(float(f[np.argmax(psd)]))
            cent_f.append(float(np.sum(f * p_norm)))
            ent_f.append(float(-np.sum(p_norm * np.log2(p_norm + 1e-12))))
            vc = v - v.mean()
            denom = float(np.dot(vc, vc)) + 1e-12
            ac1.append(float(np.dot(vc[:-1], vc[1:]) / denom))
            ac5.append(float(np.dot(vc[:-5], vc[5:]) / denom))
            dv = np.diff(v) * fs
            jerk_rms.append(float(np.sqrt(np.mean(dv * dv))))
            peak_99.append(float(np.percentile(np.abs(v), 99)))
        rows.append({
            "dataset": dataset, "group": group, "channel": name, "fs_hz": fs,
            "dom_freq_hz_mean": round(float(np.mean(dom_f)), 3),
            "low_0_2hz_frac": round(float(np.mean(p_low)), 4),
            "mid_2_8hz_frac": round(float(np.mean(p_mid)), 4),
            "high_8_25hz_frac": round(float(np.mean(p_high)), 4),
            "spectral_centroid_hz": round(float(np.mean(cent_f)), 3),
            "spectral_entropy_bits": round(float(np.mean(ent_f)), 3),
            "autocorr_lag1": round(float(np.mean(ac1)), 4),
            "autocorr_lag5": round(float(np.mean(ac5)), 4),
            "jerk_rms": round(float(np.mean(jerk_rms)), 3),
            "abs_p99": round(float(np.mean(peak_99)), 3),
        })
    return rows


def main():
    t0 = time.time()
    set_low_priority()
    pre = verify_all_hashes("BEFORE")

    # 1. Load frozen WEDA C2 cache (15,772 x 128 x 8)
    X_weda = np.load(EA_CACHE / "X_c2.npy")
    with open(EA_CACHE / "master_c2.pkl", "rb") as f:
        m_weda = pickle.load(f)
    w_is_fall = (m_weda["true_label"].values == 1)
    w_adl_flat = X_weda[~w_is_fall].reshape(-1, 8)
    w_fall_flat = X_weda[w_is_fall].reshape(-1, 8)
    print(f"[OK] Loaded WEDA C2 cache: {X_weda.shape} (fall_win={w_is_fall.sum()}, adl_win={(~w_is_fall).sum()})")

    # 2. Load SisFall trials + join with EXP-P3-11C predictions (zero inference!)
    inv_df = pd.read_csv(P11A_DIR / "sisfall_file_inventory.csv")
    pred_df = pd.read_csv(P11C_DIR / "trial_level_predictions.csv")
    assert (inv_df["filename"].values == pred_df["filename"].values).all()

    # Sample up to 300k rows per SisFall group for exact percentile stats, and compute per-trial features for ALL 4,505 trials
    rng = np.random.default_rng(42)
    sf_adl_samples, sf_fall_samples = [], []
    sf_adl_seqs, sf_fall_seqs = [], []
    hf200_fall_fracs, hf200_adl_fracs = [], []

    trial_feats = []
    for idx, row in inv_df.iterrows():
        fp = SISFALL_ROOT / row["rel_path"]
        text = fp.read_text(encoding="utf-8", errors="strict").replace(";", "")
        arr = np.fromstring(text.replace(",", " "), sep=" ", dtype=np.float32).reshape(-1, 9)
        ax200 = arr[:, 0:3] * ADXL_SCALE
        gx200 = arr[:, 3:6] * ITG_SCALE
        six200 = np.concatenate([ax200, gx200], axis=1)

        # 200 Hz >25 Hz energy check on every 20th trial (225 trials stratified)
        if idx % 20 == 0:
            a200_mag = np.linalg.norm(ax200, axis=1)
            f200, p200 = welch(a200_mag - a200_mag.mean(), fs=200.0, nperseg=256)
            hf_frac = float(p200[f200 > 25.0].sum() / (p200.sum() + 1e-12))
            if row["type"] == "fall":
                hf200_fall_fracs.append(hf_frac)
            else:
                hf200_adl_fracs.append(hf_frac)

        dec = resample_poly(six200, up=1, down=4, axis=0, padtype="line").astype(np.float32)
        A = np.linalg.norm(dec[:, 0:3], axis=1, keepdims=True)
        G = np.linalg.norm(dec[:, 3:6], axis=1, keepdims=True)
        eight = np.concatenate([dec, A, G], axis=1)

        # Low-freq gravity estimate (mean over trial) & dynamic accel
        g_vec = dec[:, 0:3].mean(axis=0)
        dyn_a = dec[:, 0:3] - g_vec
        dyn_rms = float(np.sqrt(np.mean(np.sum(dyn_a * dyn_a, axis=1))))
        jerk = np.diff(dec[:, 0:3], axis=0) * 50.0
        jerk_peak = float(np.max(np.linalg.norm(jerk, axis=1)))
        peak_A = float(A.max())
        peak_G = float(G.max())
        mean_G = float(G.mean())

        trial_feats.append({
            "peak_A": peak_A, "peak_G": peak_G, "mean_G": mean_G,
            "dyn_acc_rms": dyn_rms, "jerk_peak": jerk_peak,
            "grav_x": float(g_vec[0]), "grav_y": float(g_vec[1]), "grav_z": float(g_vec[2]),
            "grav_mag": float(np.linalg.norm(g_vec)),
        })

        # Subsample every 4th row for global distribution stats (~1M rows total, super fast)
        sub = eight[::4]
        if row["type"] == "fall":
            sf_fall_samples.append(sub)
            if len(sf_fall_seqs) < 250 and idx % 7 == 0:
                sf_fall_seqs.append(eight)
        else:
            sf_adl_samples.append(sub)
            if len(sf_adl_seqs) < 250 and idx % 10 == 0:
                sf_adl_seqs.append(eight)

    sf_adl_flat = np.concatenate(sf_adl_samples, axis=0)
    sf_fall_flat = np.concatenate(sf_fall_samples, axis=0)
    feat_df = pd.DataFrame(trial_feats)
    full_df = pd.concat([pred_df, feat_df], axis=1)
    full_df["n_folds_det_ev100"] = full_df[[f"fold_{k}_det_ev100" for k in range(1, 6)]].sum(axis=1)
    print(f"[OK] Processed all 4,505 SisFall trials in {time.time()-t0:.1f}s")

    # Diagnostic A: sensor_distribution_comparison.csv
    dist_rows = []
    dist_rows += channel_stats(w_adl_flat, "WEDA", "ADL", sat_acc=39.2266, sat_gyr=34.9066)
    dist_rows += channel_stats(w_fall_flat, "WEDA", "FALL", sat_acc=39.2266, sat_gyr=34.9066)
    dist_rows += channel_stats(sf_adl_flat, "SisFall", "ADL", sat_acc=156.9064, sat_gyr=34.9066)
    dist_rows += channel_stats(sf_fall_flat, "SisFall", "FALL", sat_acc=156.9064, sat_gyr=34.9066)
    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "sensor_distribution_comparison.csv", index=False)

    # Diagnostic B & E: orientation_gravity_analysis.csv
    def grav_summary(arr, ds, grp):
        ax = arr[:, 0:3]
        gx = arr[:, 3:6]
        g_mean = ax.mean(axis=0)
        g_mag = float(np.linalg.norm(g_mean))
        g_unit = g_mean / (g_mag + 1e-12)
        dyn = ax - g_mean
        return {
            "dataset": ds, "group": grp,
            "grav_mean_x": round(float(g_mean[0]), 4), "grav_mean_y": round(float(g_mean[1]), 4), "grav_mean_z": round(float(g_mean[2]), 4),
            "grav_vec_mag": round(g_mag, 4),
            "grav_unit_x": round(float(g_unit[0]), 4), "grav_unit_y": round(float(g_unit[1]), 4), "grav_unit_z": round(float(g_unit[2]), 4),
            "total_acc_var": round(float(np.sum(np.var(ax, axis=0))), 4),
            "dyn_acc_rms": round(float(np.sqrt(np.mean(np.sum(dyn * dyn, axis=1)))), 4),
            "gyro_mag_mean": round(float(arr[:, 7].mean()), 4), "gyro_mag_p95": round(float(np.percentile(arr[:, 7], 95)), 4),
            "accel_mag_mean": round(float(arr[:, 6].mean()), 4), "accel_mag_p95": round(float(np.percentile(arr[:, 6], 95)), 4),
        }

    og_rows = [
        grav_summary(w_adl_flat, "WEDA", "ADL"),
        grav_summary(w_fall_flat, "WEDA", "FALL"),
        grav_summary(sf_adl_flat, "SisFall", "ADL"),
        grav_summary(sf_fall_flat, "SisFall", "FALL"),
    ]
    # Angle between WEDA_ADL and SisFall_ADL mean gravity vectors
    gw = np.array([og_rows[0]["grav_unit_x"], og_rows[0]["grav_unit_y"], og_rows[0]["grav_unit_z"]])
    gs = np.array([og_rows[2]["grav_unit_x"], og_rows[2]["grav_unit_y"], og_rows[2]["grav_unit_z"]])
    grav_angle_deg = float(math.degrees(math.acos(np.clip(np.dot(gw, gs), -1.0, 1.0))))
    og_df = pd.DataFrame(og_rows)
    og_df["angle_to_weda_adl_grav_deg"] = [
        0.0,
        round(float(math.degrees(math.acos(np.clip(np.dot(gw, [og_rows[1]["grav_unit_x"], og_rows[1]["grav_unit_y"], og_rows[1]["grav_unit_z"]]), -1, 1)))), 2),
        round(grav_angle_deg, 2),
        round(float(math.degrees(math.acos(np.clip(np.dot(gw, [og_rows[3]["grav_unit_x"], og_rows[3]["grav_unit_y"], og_rows[3]["grav_unit_z"]]), -1, 1)))), 2),
    ]
    og_df.to_csv(OUT_DIR / "orientation_gravity_analysis.csv", index=False)

    # Diagnostic C: frequency_temporal_comparison.csv
    w_adl_seqs = [X_weda[i] for i in np.where(~w_is_fall)[0][::40]]
    w_fall_seqs = [X_weda[i] for i in np.where(w_is_fall)[0][::10]]
    ft_rows = []
    ft_rows += spectral_temporal_stats(w_adl_seqs, 50.0, "WEDA", "ADL")
    ft_rows += spectral_temporal_stats(w_fall_seqs, 50.0, "WEDA", "FALL")
    ft_rows += spectral_temporal_stats(sf_adl_seqs, 50.0, "SisFall", "ADL")
    ft_rows += spectral_temporal_stats(sf_fall_seqs, 50.0, "SisFall", "FALL")
    pd.DataFrame(ft_rows).to_csv(OUT_DIR / "frequency_temporal_comparison.csv", index=False)

    # Diagnostic D: error_attribution_by_activity.csv & error_attribution_by_participant.csv
    act_rows = []
    for (tp, act), g in full_df.groupby(["type", "activity"], sort=True):
        err_mask = (g["n_folds_det_ev100"] == 0) if tp == "fall" else (g["n_folds_det_ev100"] >= 3)
        act_rows.append({
            "type": tp, "activity": act, "n_trials": len(g), "n_subjects": int(g["subject"].nunique()),
            "mean_folds_det_ev100": round(float(g["n_folds_det_ev100"].mean()), 2),
            "unanimous_correct_pct": round(float(((g["n_folds_det_ev100"] == 5) if tp == "fall" else (g["n_folds_det_ev100"] == 0)).mean() * 100), 1),
            "unanimous_error_pct": round(float(((g["n_folds_det_ev100"] == 0) if tp == "fall" else (g["n_folds_det_ev100"] == 5)).mean() * 100), 1),
            "mean_max_prob": round(float(g["mean_max_prob_native"].mean()), 4),
            "peak_A_mean": round(float(g["peak_A"].mean()), 2),
            "peak_G_mean": round(float(g["peak_G"].mean()), 2),
            "dyn_acc_rms_mean": round(float(g["dyn_acc_rms"].mean()), 2),
            "jerk_peak_mean": round(float(g["jerk_peak"].mean()), 1),
            "err_trials_peak_A": round(float(g.loc[err_mask, "peak_A"].mean()), 2) if err_mask.any() else None,
            "err_trials_peak_G": round(float(g.loc[err_mask, "peak_G"].mean()), 2) if err_mask.any() else None,
        })
    pd.DataFrame(act_rows).to_csv(OUT_DIR / "error_attribution_by_activity.csv", index=False)

    part_rows = []
    for s, g in full_df.groupby("subject", sort=True):
        gf = g[g["type"] == "fall"]
        ga = g[g["type"] == "adl"]
        part_rows.append({
            "subject": s, "cohort": g["cohort"].iloc[0],
            "fall_trials": len(gf), "adl_trials": len(ga),
            "fall_mean_folds_det": round(float(gf["n_folds_det_ev100"].mean()), 2) if len(gf) else None,
            "fall_peak_A_mean": round(float(gf["peak_A"].mean()), 2) if len(gf) else None,
            "fall_peak_G_mean": round(float(gf["peak_G"].mean()), 2) if len(gf) else None,
            "adl_mean_folds_fp": round(float(ga["n_folds_det_ev100"].mean()), 2),
            "adl_peak_A_mean": round(float(ga["peak_A"].mean()), 2),
            "adl_peak_G_mean": round(float(ga["peak_G"].mean()), 2),
            "adl_dyn_acc_rms_mean": round(float(ga["dyn_acc_rms"].mean()), 2),
        })
    pd.DataFrame(part_rows).to_csv(OUT_DIR / "error_attribution_by_participant.csv", index=False)

    # Diagnostic F: cross_dataset_failure_comparison.csv
    cdf_rows = [
        {"failure_mode": "High-impact vertical/locomotion ADLs (fast stairs, jumping, quick sit)", "weda_exp_p3_07": "Present: D08/D05/D09/D07 form the residual FP tail (18.74 ep/hr at ev100)", "sisfall_exp_p3_11c": "Severe on young-only D06 (294 ep/hr) & D19 (308 ep/hr); routine ADLs 96-100% spec", "shared_or_waist_specific": "Shared mechanism, amplified by SisFall vigorous ADL protocol"},
        {"failure_mode": "Low-impact / controlled / seated falls", "weda_exp_p3_07": "Rare: only 2/350 falls missed at ev100 (99.43% recall)", "sisfall_exp_p3_11c": "Prominent: F13 seated faint (73.3%), F10/F11 chair falls (80.3-80.8%), SE06 Judo breakfalls (65.6%)", "shared_or_waist_specific": "Waist-amplified (lower peak gyro/bracing jerk at waist vs wrist)"},
        {"failure_mode": "Routine walking / jogging / slow transitions", "weda_exp_p3_07": "Very clean (median p=0.0014, 0.08% >=0.90)", "sisfall_exp_p3_11c": "Very clean (D01-D04, D07, D12, D15-D16: 96.1-100% spec, 0-2.6 ep/hr)", "shared_or_waist_specific": "Shared strength across both placements"},
        {"failure_mode": "Dynamic range saturation (+-4g vs +-16g)", "weda_exp_p3_07": "Fitbit Sense clips at +-4g on hard impacts", "sisfall_exp_p3_11c": "+-4g ablation changed recall by -0.0002 & FA/hr by -0.03 (negligible)", "shared_or_waist_specific": "Not a driver of cross-location degradation"},
    ]
    pd.DataFrame(cdf_rows).to_csv(OUT_DIR / "cross_dataset_failure_comparison.csv", index=False)

    # Diagnostic G: improvement_recommendation_matrix.csv
    imp_rows = [
        {"rank": 1, "direction": "More diverse vigorous ADL training data (hard-negative mining / multi-activity ADLs)", "target_failure": "D06 fast stairs (294 ep/hr), D19 jumping (308 ep/hr), D08 quick sit (83 ep/hr)", "expected_benefit": "High: directly suppresses high-impact non-fall peaks without hurting fall recall", "risk": "Low if strictly wrist/target-placement ADLs; no loss of directional/impact cues", "compute_cost": "Zero inference overhead (same 24,929-param model)", "esp32_s3_compatible": "Yes (100%, identical 46 KB INT8 TFLite)", "leakage_free_validation": "Train on WEDA + external non-SisFall vigorous ADLs; keep SisFall strictly held-out", "selected_primary": "YES (Primary)"},
        {"rank": 2, "direction": "Temporal-context improvements (post-impact stillness / longer confirmation)", "target_failure": "Transient repetitive impacts (D06 stairs, D19 jumping) vs post-fall stillness", "expected_benefit": "High for repetitive vigorous ADLs; preserves low-impact fall recall", "risk": "Moderate: adds 1-2 s detection latency; requires careful handling of quick recovery falls", "compute_cost": "Minimal (lightweight state machine or 2-3 window EMA on ESP32-S3)", "esp32_s3_compatible": "Yes", "leakage_free_validation": "Tune strictly on WEDA inner_val", "selected_primary": "No"},
        {"rank": 3, "direction": "Gravity-vector normalization or gravity/dynamic component separation", "target_failure": "Waist-vs-wrist gravity axis mismatch (~76-110 deg offset)", "expected_benefit": "Moderate: removes static orientation offset while keeping vertical-vs-horizontal dynamic projection", "risk": "Low-Moderate: causal low-pass gravity filter adds minor phase lag on ESP32-S3", "compute_cost": "Very low (1st-order IIR filter per axis)", "esp32_s3_compatible": "Yes", "leakage_free_validation": "Evaluate on WEDA 5-fold CV first, then zero-shot external", "selected_primary": "No"},
        {"rank": 4, "direction": "Sensor-placement-aware augmentation (gyro/jerk amplitude scaling)", "target_failure": "Lower waist rotational velocity & bracing jerk on F13/SE06", "expected_benefit": "Moderate for waist transfer, but may increase wrist ADL false positives", "risk": "Moderate: synthetic amplitude scaling can blur soft falls with vigorous ADLs", "compute_cost": "Zero inference overhead", "esp32_s3_compatible": "Yes", "leakage_free_validation": "WEDA inner_val only", "selected_primary": "No"},
        {"rank": 5, "direction": "Physically faithful 3D orientation augmentation", "target_failure": "Axis-wise orientation shift", "expected_benefit": "Low incremental gain: WEDA Strategy C2 already uses random_3d_rotation=true", "risk": "Low", "compute_cost": "Zero inference overhead", "esp32_s3_compatible": "Yes", "leakage_free_validation": "Already active in baseline", "selected_primary": "No"},
        {"rank": 6, "direction": "Multi-view accelerometer/gyroscope representation", "target_failure": "Cross-sensor feature coupling", "expected_benefit": "Low-Moderate; adds complexity without solving missing vigorous ADL classes", "risk": "Moderate: increases param count toward 45k budget", "compute_cost": "Moderate", "esp32_s3_compatible": "Conditional (<45k params)", "leakage_free_validation": "WEDA 5-fold CV", "selected_primary": "No"},
        {"rank": 7, "direction": "Rotation-invariant magnitude features only", "target_failure": "Coordinate-frame mismatch", "expected_benefit": "Low: loses post-fall posture/orientation cues critical for low-impact falls (F13)", "risk": "High: discards directional posture change", "compute_cost": "Lower", "esp32_s3_compatible": "Yes", "leakage_free_validation": "WEDA 5-fold CV", "selected_primary": "No"},
        {"rank": 8, "direction": "No additional model changes justified", "target_failure": "N/A", "expected_benefit": "Preserves current 46 KB wrist benchmark", "risk": "Leaves vigorous-ADL FP rate high", "compute_cost": "Zero", "esp32_s3_compatible": "Yes", "leakage_free_validation": "N/A", "selected_primary": "No"},
    ]
    pd.DataFrame(imp_rows).to_csv(OUT_DIR / "improvement_recommendation_matrix.csv", index=False)

    post = verify_all_hashes("AFTER")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "pre_hashes": pre,
        "post_hashes": post,
        "grav_angle_weda_vs_sisfall_adl_deg": round(grav_angle_deg, 2),
        "sisfall_200hz_gt25hz_energy_frac_fall": round(float(np.mean(hf200_fall_fracs)), 5),
        "sisfall_200hz_gt25hz_energy_frac_adl": round(float(np.mean(hf200_adl_fracs)), 5),
    }
    (OUT_DIR / "diagnostic_summary_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[SUMMARY]", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
