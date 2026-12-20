"""EXP-P3-11C — SisFall Zero-Shot Cross-Location Evaluation Runner.

Strictly implements the approved EXP-P3-11B protocol:
- Zero training, zero fine-tuning, zero SisFall normalization/threshold fitting
- 5 frozen InceptionLite_L1 fold checkpoints + paired WEDA inner_train normalizers + WEDA inner_val thresholds
- Safe CPU policy (intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS)
- Verifies 63 frozen hashes before and after execution.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"))

SISFALL_ROOT = ROOT / "data" / "sisfall" / "extracted"
INV_CSV = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11a" / "sisfall_file_inventory.csv"
P06_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"
P2B_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2" / "completed_folds"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CKPT_HASHES = {
    "fold_1": "60e504b69185b48d608ca79e5544e121f9a63ce823f2488383f9b36a707e46d9",
    "fold_2": "6cb4962282b1c68e144e8efe57be65e38c7fa342c3323c65d2d08af22dd964c9",
    "fold_3": "e31648d509792adfb5b1b812d676e28b636080a31a6cbbaacc1983d16f46723a",
    "fold_4": "d516d8e147ab9c5fd8e0a1d623affb54900bf29ab73ff2dba97472ff91384c16",
    "fold_5": "96d83962d1b5800d35967e9e097af5e80548959621d8ec5c4545f446c8d8b3c4",
}
EXPECTED_SEL_HASH = "e3b16f420fa1930e5047025171cfbc79af621b457f925538270e58d10a9eae7e"

ADXL_SCALE = (32.0 / 8192.0) * 9.80665
ITG_SCALE = (4000.0 / 65536.0) * (math.pi / 180.0)
CLIP_4G = 4.0 * 9.80665  # 39.2266 m/s^2


def set_safe_cpu_policy():
    try:
        p = psutil.Process(os.getpid())
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def verify_frozen_manifest(label: str) -> dict:
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mismatches = []
    for rel, expected in manifest.items():
        fp = ROOT / rel
        if not fp.exists():
            mismatches.append(f"MISSING:{rel}")
        else:
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            if actual != expected:
                mismatches.append(f"MISMATCH:{rel}")
    assert len(mismatches) == 0, f"Frozen manifest check ({label}) FAILED: {mismatches}"
    print(f"[OK] Frozen manifest ({label}): {len(manifest)}/{len(manifest)} verified, 0 mismatches.")
    return {"checked": len(manifest), "mismatches": 0}


def verify_exp_p3_06_hashes():
    sel_h = hashlib.sha256((P06_DIR / "selected_parameters.json").read_bytes()).hexdigest()
    assert sel_h == EXPECTED_SEL_HASH, f"selected_parameters.json hash mismatch: {sel_h}"
    for k, exp_h in EXPECTED_CKPT_HASHES.items():
        fp = P06_DIR / "checkpoints" / f"{k}_best.weights.h5"
        act_h = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert act_h == exp_h, f"{k} checkpoint hash mismatch: {act_h}"
    print("[OK] All 5 InceptionLite_L1 checkpoints + selected_parameters.json SHA-256 verified.")


def count_episodes(binary_seq: np.ndarray) -> int:
    if len(binary_seq) == 0:
        return 0
    b = binary_seq.astype(np.int8)
    # Count rising edges (0 -> 1), plus 1 if starts at 1
    return int(b[0] + np.sum((b[1:] == 1) & (b[:-1] == 0)))


def load_and_window_sisfall(inv_df: pd.DataFrame):
    """Load all 4,505 SisFall trials, decimate 200->50 Hz, compute A/G, slice 128x8 stride 32."""
    t0 = time.time()
    all_windows = []
    trial_starts = []
    trial_counts = []

    cursor = 0
    for idx, row in inv_df.iterrows():
        fp = SISFALL_ROOT / row["rel_path"]
        assert "__MACOSX" not in str(fp), f"Blocked __MACOSX path: {fp}"
        # Fast semicolon-stripped parse
        text = fp.read_text(encoding="utf-8", errors="strict").replace(";", "")
        arr = np.fromstring(text.replace(",", " "), sep=" ", dtype=np.float32)
        arr = arr.reshape(-1, 9)
        ax = arr[:, 0:3] * ADXL_SCALE
        gx = arr[:, 3:6] * ITG_SCALE
        six = np.concatenate([ax, gx], axis=1)  # (N_200, 6)

        # Exact 4x zero-phase anti-aliased decimation (200 -> 50 Hz)
        dec = resample_poly(six, up=1, down=4, axis=0, padtype="line").astype(np.float32)
        A = np.linalg.norm(dec[:, 0:3], axis=1, keepdims=True)
        G = np.linalg.norm(dec[:, 3:6], axis=1, keepdims=True)
        eight = np.concatenate([dec, A, G], axis=1)  # (N_50, 8)

        n50 = eight.shape[0]
        assert n50 >= 128, f"Trial too short at 50 Hz: {row['filename']} ({n50})"
        starts = range(0, n50 - 128 + 1, 32)
        wins = np.stack([eight[s : s + 128] for s in starts], axis=0)  # (W, 128, 8)
        all_windows.append(wins)
        trial_starts.append(cursor)
        trial_counts.append(len(wins))
        cursor += len(wins)

        if (idx + 1) % 1000 == 0:
            print(f"  Loaded & windowed {idx + 1}/{len(inv_df)} trials ({cursor} windows, {time.time()-t0:.1f}s)")

    X_native = np.concatenate(all_windows, axis=0).astype(np.float32)
    del all_windows
    gc.collect()
    print(f"[OK] Windowed {len(inv_df)} trials -> X_native {X_native.shape} ({X_native.nbytes/1e6:.1f} MB) in {time.time()-t0:.1f}s")
    return X_native, np.array(trial_starts, dtype=np.int64), np.array(trial_counts, dtype=np.int64)


def predict_in_chunks(model, X_raw: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip_val: float, clip4g: bool) -> np.ndarray:
    n = len(X_raw)
    preds = np.empty(n, dtype=np.float32)
    chunk = 8192
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        xb = X_raw[s:e].copy()
        if clip4g:
            xb[:, :, 0:3] = np.clip(xb[:, :, 0:3], -CLIP_4G, CLIP_4G)
            xb[:, :, 6] = np.linalg.norm(xb[:, :, 0:3], axis=2)
        xb = np.clip((xb - mu) / sd, -clip_val, clip_val)
        preds[s:e] = model.predict(xb, batch_size=512, verbose=0).reshape(-1)
    return preds


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_metrics_for_config(inv_df: pd.DataFrame, max_probs: np.ndarray, ep_counts: np.ndarray, thr: float) -> dict:
    is_fall = (inv_df["type"].values == "fall")
    is_adl = ~is_fall
    is_young = (inv_df["cohort"].values == "young")
    is_elder = (inv_df["cohort"].values == "elder")
    det = (max_probs >= thr)
    dur_hr = inv_df["duration_sec_200hz"].values / 3600.0

    def sub_stats(mask_f, mask_a):
        nf = int(mask_f.sum())
        tp = int((det & mask_f).sum())
        na = int(mask_a.sum())
        fp_tr = int((det & mask_a).sum())
        fp_ep = int(ep_counts[mask_a].sum())
        adl_hr = float(dur_hr[mask_a].sum())
        return {
            "fall_detected": tp,
            "fall_total": nf,
            "fall_recall": tp / nf if nf > 0 else float("nan"),
            "adl_fp_trials": fp_tr,
            "adl_total": na,
            "adl_specificity": (na - fp_tr) / na if na > 0 else float("nan"),
            "adl_fp_trial_rate": fp_tr / na if na > 0 else float("nan"),
            "adl_dur_hr": adl_hr,
            "adl_trial_fp_per_hr": fp_tr / adl_hr if adl_hr > 0 else float("nan"),
            "adl_episode_fa_count": fp_ep,
            "adl_episode_fa_per_hr": fp_ep / adl_hr if adl_hr > 0 else float("nan"),
        }

    overall = sub_stats(is_fall, is_adl)
    young = sub_stats(is_fall & is_young, is_adl & is_young)
    elder = sub_stats(is_fall & is_elder, is_adl & is_elder)
    roc = float(roc_auc_score(is_fall.astype(int), max_probs))
    pr = float(average_precision_score(is_fall.astype(int), max_probs))
    roc_y = float(roc_auc_score(is_fall[is_young].astype(int), max_probs[is_young]))
    pr_y = float(average_precision_score(is_fall[is_young].astype(int), max_probs[is_young]))
    return {
        "overall": overall,
        "young": young,
        "elder": elder,
        "trial_roc_auc_overall": roc,
        "trial_pr_auc_overall": pr,
        "trial_roc_auc_young": roc_y,
        "trial_pr_auc_young": pr_y,
    }


def subject_bootstrap_ci(inv_df: pd.DataFrame, fold_det_mat: np.ndarray, fold_ep_mat: np.ndarray, B: int = 2000, seed: int = 42) -> dict:
    """Subject-clustered bootstrap (B=2000) on 5-fold mean metrics."""
    rng = np.random.default_rng(seed)
    subjects = inv_df["subject"].unique()
    young_subjs = sorted([s for s in subjects if s.startswith("SA")])
    elder_subjs = sorted([s for s in subjects if s.startswith("SE")])

    # Pre-aggregate per subject (averaged across 5 folds)
    det_mean = fold_det_mat.mean(axis=0)  # (N_trials,)
    ep_mean = fold_ep_mat.mean(axis=0)
    is_fall = (inv_df["type"].values == "fall")
    dur_hr = inv_df["duration_sec_200hz"].values / 3600.0

    subj_data = {}
    for s in subjects:
        m = (inv_df["subject"].values == s)
        mf = m & is_fall
        ma = m & (~is_fall)
        subj_data[s] = (
            float(det_mean[mf].sum()), int(mf.sum()),
            float(det_mean[ma].sum()), int(ma.sum()),
            float(ep_mean[ma].sum()), float(dur_hr[ma].sum()),
        )

    def boot_group(s_list, compute_fall=True):
        n_s = len(s_list)
        rec_arr, spec_arr, ep_hr_arr, tr_hr_arr = [], [], [], []
        for _ in range(B):
            samp = rng.choice(s_list, size=n_s, replace=True)
            tp = nf = fp_tr = na = fp_ep = hr = 0.0
            for s in samp:
                a, b, c, d, e, f = subj_data[s]
                tp += a; nf += b; fp_tr += c; na += d; fp_ep += e; hr += f
            if compute_fall and nf > 0:
                rec_arr.append(tp / nf)
            spec_arr.append((na - fp_tr) / na)
            ep_hr_arr.append(fp_ep / hr)
            tr_hr_arr.append(fp_tr / hr)
        res = {
            "adl_specificity_ci95": [float(np.percentile(spec_arr, 2.5)), float(np.percentile(spec_arr, 97.5))],
            "adl_episode_fa_per_hr_ci95": [float(np.percentile(ep_hr_arr, 2.5)), float(np.percentile(ep_hr_arr, 97.5))],
            "adl_trial_fp_per_hr_ci95": [float(np.percentile(tr_hr_arr, 2.5)), float(np.percentile(tr_hr_arr, 97.5))],
        }
        if compute_fall and rec_arr:
            res["fall_recall_ci95"] = [float(np.percentile(rec_arr, 2.5)), float(np.percentile(rec_arr, 97.5))]
        return res

    # Stratified overall bootstrap (resample 23 young + 15 elder)
    ov_rec, ov_spec, ov_ep, ov_tr = [], [], [], []
    for _ in range(B):
        s_y = rng.choice(young_subjs, size=len(young_subjs), replace=True)
        s_e = rng.choice(elder_subjs, size=len(elder_subjs), replace=True)
        tp = nf = fp_tr = na = fp_ep = hr = 0.0
        for s in np.concatenate([s_y, s_e]):
            a, b, c, d, e, f = subj_data[s]
            tp += a; nf += b; fp_tr += c; na += d; fp_ep += e; hr += f
        ov_rec.append(tp / nf)
        ov_spec.append((na - fp_tr) / na)
        ov_ep.append(fp_ep / hr)
        ov_tr.append(fp_tr / hr)

    # SE06 exact Wilson CI (single elderly fall subject)
    se06_tp, se06_nf = subj_data["SE06"][0], subj_data["SE06"][1]
    se06_w = wilson_ci(int(round(se06_tp)), int(se06_nf))

    return {
        "B": B,
        "seed": seed,
        "overall_stratified": {
            "fall_recall_ci95": [float(np.percentile(ov_rec, 2.5)), float(np.percentile(ov_rec, 97.5))],
            "adl_specificity_ci95": [float(np.percentile(ov_spec, 2.5)), float(np.percentile(ov_spec, 97.5))],
            "adl_episode_fa_per_hr_ci95": [float(np.percentile(ov_ep, 2.5)), float(np.percentile(ov_ep, 97.5))],
            "adl_trial_fp_per_hr_ci95": [float(np.percentile(ov_tr, 2.5)), float(np.percentile(ov_tr, 97.5))],
        },
        "young_23_subjects": boot_group(young_subjs, compute_fall=True),
        "elder_15_subjects_adl_only": boot_group(elder_subjs, compute_fall=False),
        "elder_se06_single_subject_fall_wilson_ci95": [se06_w[0], se06_w[1]],
    }


def main():
    t_start = time.time()
    set_safe_cpu_policy()
    pre_hash = verify_frozen_manifest("BEFORE")
    verify_exp_p3_06_hashes()

    inv_df = pd.read_csv(INV_CSV)
    assert len(inv_df) == 4505, f"Expected 4505 trials, got {len(inv_df)}"
    X_native, t_starts, t_counts = load_and_window_sisfall(inv_df)

    sel_params = json.loads((P06_DIR / "selected_parameters.json").read_text(encoding="utf-8"))["selected_parameters"]

    import run_exp_p3_06 as P306

    fold_rows = []
    # Store per-fold trial max_prob and primary val_ev100 episodes/detections
    native_max_probs = np.zeros((5, len(inv_df)), dtype=np.float32)
    native_det_ev100 = np.zeros((5, len(inv_df)), dtype=np.int8)
    native_ep_ev100 = np.zeros((5, len(inv_df)), dtype=np.int32)
    native_det_f1 = np.zeros((5, len(inv_df)), dtype=np.int8)
    native_ep_f1 = np.zeros((5, len(inv_df)), dtype=np.int32)

    clip4g_det_ev100 = np.zeros((5, len(inv_df)), dtype=np.int8)
    clip4g_ep_ev100 = np.zeros((5, len(inv_df)), dtype=np.int32)

    for fold_idx in range(1, 6):
        fk = f"fold_{fold_idx}"
        f_t0 = time.time()
        f_norm = json.loads((P2B_FOLDS / f"{fk}_complete.json").read_text(encoding="utf-8"))["normalization"]
        mu = np.array(f_norm["mean"], dtype=np.float32).reshape(1, 1, 8)
        sd = np.array(f_norm["std"], dtype=np.float32).reshape(1, 1, 8)
        clip_val = float(f_norm["clip"])
        thrs = sel_params[fk]["thresholds"]

        model = P306.build_inception_cnn()
        model.load_weights(P06_DIR / "checkpoints" / f"{fk}_best.weights.h5")

        for mode_name, use_clip4g in [("native", False), ("clip4g_ablation", True)]:
            win_probs = predict_in_chunks(model, X_native, mu, sd, clip_val, clip4g=use_clip4g)

            # Aggregate per trial
            mp = np.empty(len(inv_df), dtype=np.float32)
            ep_by_thr = {tk: np.empty(len(inv_df), dtype=np.int32) for tk in ["val_ev100", "val_f1_max", "historical_ref_0.45"]}
            for i in range(len(inv_df)):
                s0 = t_starts[i]
                s1 = s0 + t_counts[i]
                wp = win_probs[s0:s1]
                mp[i] = float(wp.max())
                for tk in ep_by_thr:
                    ep_by_thr[tk][i] = count_episodes(wp >= float(thrs[tk]))

            if mode_name == "native":
                native_max_probs[fold_idx - 1] = mp
                native_det_ev100[fold_idx - 1] = (mp >= float(thrs["val_ev100"])).astype(np.int8)
                native_ep_ev100[fold_idx - 1] = ep_by_thr["val_ev100"]
                native_det_f1[fold_idx - 1] = (mp >= float(thrs["val_f1_max"])).astype(np.int8)
                native_ep_f1[fold_idx - 1] = ep_by_thr["val_f1_max"]
            else:
                clip4g_det_ev100[fold_idx - 1] = (mp >= float(thrs["val_ev100"])).astype(np.int8)
                clip4g_ep_ev100[fold_idx - 1] = ep_by_thr["val_ev100"]

            for tk in ["val_ev100", "val_f1_max", "historical_ref_0.45"]:
                thr_val = float(thrs[tk])
                m = compute_metrics_for_config(inv_df, mp, ep_by_thr[tk], thr_val)
                fold_rows.append({
                    "input_mode": mode_name,
                    "threshold_policy": tk,
                    "is_primary": (mode_name == "native" and tk == "val_ev100"),
                    "fold": fold_idx,
                    "threshold": thr_val,
                    "fall_detected": m["overall"]["fall_detected"],
                    "fall_total": m["overall"]["fall_total"],
                    "fall_recall_overall": round(m["overall"]["fall_recall"], 4),
                    "fall_recall_young": round(m["young"]["fall_recall"], 4),
                    "fall_recall_elder_se06": round(m["elder"]["fall_recall"], 4),
                    "adl_fp_trials": m["overall"]["adl_fp_trials"],
                    "adl_total": m["overall"]["adl_total"],
                    "adl_specificity_overall": round(m["overall"]["adl_specificity"], 4),
                    "adl_specificity_young": round(m["young"]["adl_specificity"], 4),
                    "adl_specificity_elder": round(m["elder"]["adl_specificity"], 4),
                    "adl_fp_trial_rate_overall": round(m["overall"]["adl_fp_trial_rate"], 4),
                    "adl_trial_fp_per_hr_overall": round(m["overall"]["adl_trial_fp_per_hr"], 2),
                    "adl_episode_fa_per_hr_overall": round(m["overall"]["adl_episode_fa_per_hr"], 2),
                    "adl_episode_fa_per_hr_young": round(m["young"]["adl_episode_fa_per_hr"], 2),
                    "adl_episode_fa_per_hr_elder": round(m["elder"]["adl_episode_fa_per_hr"], 2),
                    "trial_roc_auc_overall": round(m["trial_roc_auc_overall"], 4),
                    "trial_pr_auc_overall": round(m["trial_pr_auc_overall"], 4),
                    "trial_roc_auc_young": round(m["trial_roc_auc_young"], 4),
                    "trial_pr_auc_young": round(m["trial_pr_auc_young"], 4),
                    "detection_latency": "UNAVAILABLE",
                })
        print(f"[OK] Completed {fk} (native + clip4g) in {time.time()-f_t0:.1f}s")
        del model
        gc.collect()

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT_DIR / "fold_level_metrics.csv", index=False)

    # Trial-level predictions CSV
    tr_df = inv_df[["filename", "subject", "cohort", "activity", "type", "trial", "duration_sec_200hz"]].copy()
    tr_df["n_windows_50hz"] = t_counts
    for k in range(5):
        tr_df[f"fold_{k+1}_max_prob_native"] = np.round(native_max_probs[k], 5)
        tr_df[f"fold_{k+1}_det_ev100"] = native_det_ev100[k]
        tr_df[f"fold_{k+1}_ep_ev100"] = native_ep_ev100[k]
    tr_df["mean_max_prob_native"] = np.round(native_max_probs.mean(axis=0), 5)
    tr_df.to_csv(OUT_DIR / "trial_level_predictions.csv", index=False)

    # Subject-level metrics (5-fold mean ± SD for primary val_ev100 and secondary val_f1_max)
    subj_rows = []
    for s, g in inv_df.groupby("subject", sort=True):
        idx = g.index.values
        cohort = g["cohort"].iloc[0]
        is_f = (g["type"].values == "fall")
        is_a = ~is_f
        nf, na = int(is_f.sum()), int(is_a.sum())
        adl_hr = float(g.loc[is_a, "duration_sec_200hz"].sum() / 3600.0)
        rec_ev = [float(native_det_ev100[k, idx[is_f]].mean()) for k in range(5)] if nf > 0 else [float("nan")] * 5
        spec_ev = [float(1.0 - native_det_ev100[k, idx[is_a]].mean()) for k in range(5)]
        ep_ev = [float(native_ep_ev100[k, idx[is_a]].sum() / adl_hr) for k in range(5)]
        rec_f1 = [float(native_det_f1[k, idx[is_f]].mean()) for k in range(5)] if nf > 0 else [float("nan")] * 5
        spec_f1 = [float(1.0 - native_det_f1[k, idx[is_a]].mean()) for k in range(5)]
        ep_f1 = [float(native_ep_f1[k, idx[is_a]].sum() / adl_hr) for k in range(5)]
        subj_rows.append({
            "subject": s, "cohort": cohort, "fall_trials": nf, "adl_trials": na, "adl_dur_hr": round(adl_hr, 4),
            "ev100_fall_recall_mean": round(float(np.nanmean(rec_ev)), 4) if nf > 0 else None,
            "ev100_fall_recall_sd": round(float(np.nanstd(rec_ev, ddof=1)), 4) if nf > 0 else None,
            "ev100_adl_spec_mean": round(float(np.mean(spec_ev)), 4),
            "ev100_adl_spec_sd": round(float(np.std(spec_ev, ddof=1)), 4),
            "ev100_adl_ep_fa_hr_mean": round(float(np.mean(ep_ev)), 2),
            "ev100_adl_ep_fa_hr_sd": round(float(np.std(ep_ev, ddof=1)), 2),
            "f1_fall_recall_mean": round(float(np.nanmean(rec_f1)), 4) if nf > 0 else None,
            "f1_adl_spec_mean": round(float(np.mean(spec_f1)), 4),
            "f1_adl_ep_fa_hr_mean": round(float(np.mean(ep_f1)), 2),
        })
    pd.DataFrame(subj_rows).to_csv(OUT_DIR / "subject_level_metrics.csv", index=False)

    # Fall-type metrics
    ft_rows = []
    for act, g in inv_df[inv_df["type"] == "fall"].groupby("activity", sort=True):
        idx = g.index.values
        rec_ev = [float(native_det_ev100[k, idx].mean()) for k in range(5)]
        rec_f1 = [float(native_det_f1[k, idx].mean()) for k in range(5)]
        rec_c4 = [float(clip4g_det_ev100[k, idx].mean()) for k in range(5)]
        ft_rows.append({
            "fall_type": act, "n_trials": len(idx), "n_subjects": int(g["subject"].nunique()),
            "ev100_recall_mean": round(float(np.mean(rec_ev)), 4),
            "ev100_recall_sd": round(float(np.std(rec_ev, ddof=1)), 4),
            "f1_recall_mean": round(float(np.mean(rec_f1)), 4),
            "f1_recall_sd": round(float(np.std(rec_f1, ddof=1)), 4),
            "clip4g_ev100_recall_mean": round(float(np.mean(rec_c4)), 4),
        })
    pd.DataFrame(ft_rows).to_csv(OUT_DIR / "fall_type_metrics.csv", index=False)

    # ADL-type metrics
    at_rows = []
    for act, g in inv_df[inv_df["type"] == "adl"].groupby("activity", sort=True):
        idx = g.index.values
        hr = float(g["duration_sec_200hz"].sum() / 3600.0)
        spec_ev = [float(1.0 - native_det_ev100[k, idx].mean()) for k in range(5)]
        ep_ev = [float(native_ep_ev100[k, idx].sum() / hr) for k in range(5)]
        spec_f1 = [float(1.0 - native_det_f1[k, idx].mean()) for k in range(5)]
        ep_f1 = [float(native_ep_f1[k, idx].sum() / hr) for k in range(5)]
        at_rows.append({
            "adl_type": act, "n_trials": len(idx), "n_subjects": int(g["subject"].nunique()), "dur_hr": round(hr, 4),
            "ev100_spec_mean": round(float(np.mean(spec_ev)), 4),
            "ev100_spec_sd": round(float(np.std(spec_ev, ddof=1)), 4),
            "ev100_ep_fa_hr_mean": round(float(np.mean(ep_ev)), 2),
            "ev100_ep_fa_hr_sd": round(float(np.std(ep_ev, ddof=1)), 2),
            "f1_spec_mean": round(float(np.mean(spec_f1)), 4),
            "f1_ep_fa_hr_mean": round(float(np.mean(ep_f1)), 2),
        })
    pd.DataFrame(at_rows).to_csv(OUT_DIR / "adl_type_metrics.csv", index=False)

    # Statistical summary + B=2000 subject-clustered bootstrap
    summary_stats = {}
    for (mode, pol), g in fold_df.groupby(["input_mode", "threshold_policy"]):
        key = f"{mode}__{pol}"
        summary_stats[key] = {
            col: {"mean": round(float(g[col].mean()), 4), "sd": round(float(g[col].std(ddof=1)), 4)}
            for col in [
                "fall_recall_overall", "fall_recall_young", "fall_recall_elder_se06",
                "adl_specificity_overall", "adl_specificity_young", "adl_specificity_elder",
                "adl_trial_fp_per_hr_overall", "adl_episode_fa_per_hr_overall",
                "adl_episode_fa_per_hr_young", "adl_episode_fa_per_hr_elder",
                "trial_roc_auc_overall", "trial_pr_auc_overall",
            ]
        }

    boot_ev100 = subject_bootstrap_ci(inv_df, native_det_ev100, native_ep_ev100, B=2000, seed=42)
    boot_f1 = subject_bootstrap_ci(inv_df, native_det_f1, native_ep_f1, B=2000, seed=42)

    post_hash = verify_frozen_manifest("AFTER")

    stats_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "frozen_hashes_before": pre_hash,
        "frozen_hashes_after": post_hash,
        "checkpoint_hashes": EXPECTED_CKPT_HASHES,
        "selected_parameters_hash": EXPECTED_SEL_HASH,
        "n_trials": int(len(inv_df)),
        "n_windows_50hz": int(len(X_native)),
        "n_subjects": {"total": 38, "young": 23, "elder_total": 15, "elder_with_falls": 1, "elder_adl_only": 14},
        "detection_latency": "UNAVAILABLE",
        "five_fold_summary": summary_stats,
        "subject_bootstrap_primary_native_ev100": boot_ev100,
        "subject_bootstrap_secondary_native_f1": boot_f1,
    }
    (OUT_DIR / "statistical_analysis.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # Print concise headline summary to stdout
    print("\n=== EXP-P3-11C HEADLINE SUMMARY (5-Fold Mean ± SD) ===")
    for k in ["native__val_ev100", "native__val_f1_max", "native__historical_ref_0.45", "clip4g_ablation__val_ev100"]:
        s = summary_stats[k]
        print(
            f"{k:28s} | Rec={s['fall_recall_overall']['mean']:.4f}±{s['fall_recall_overall']['sd']:.4f} "
            f"(Y={s['fall_recall_young']['mean']:.4f}, E_SE06={s['fall_recall_elder_se06']['mean']:.4f}) | "
            f"Spec={s['adl_specificity_overall']['mean']:.4f}±{s['adl_specificity_overall']['sd']:.4f} "
            f"(Y={s['adl_specificity_young']['mean']:.4f}, E={s['adl_specificity_elder']['mean']:.4f}) | "
            f"EpFA/hr={s['adl_episode_fa_per_hr_overall']['mean']:.2f}±{s['adl_episode_fa_per_hr_overall']['sd']:.2f} "
            f"(Y={s['adl_episode_fa_per_hr_young']['mean']:.2f}, E={s['adl_episode_fa_per_hr_elder']['mean']:.2f}) | "
            f"ROC={s['trial_roc_auc_overall']['mean']:.4f} PR={s['trial_pr_auc_overall']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
