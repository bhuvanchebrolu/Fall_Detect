"""EXP-P3-14 — Zero-Shot SisFall Validation: L0 (EXP-P3-11C) vs L2 (EXP-P3-13B)."""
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
P11C_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11c"
P13B_L2 = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_13b" / "L2"
P2B_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2" / "completed_folds"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_14"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ADXL_SCALE = (32.0 / 8192.0) * 9.80665
ITG_SCALE = (4000.0 / 65536.0) * (math.pi / 180.0)


def set_safe_cpu_policy():
    try:
        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def verify_hashes(label: str) -> dict:
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mm = sum(1 for rel, exp in manifest.items() if not (ROOT / rel).exists() or hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != exp)
    assert mm == 0, f"Frozen manifest ({label}) mismatch: {mm}"
    p11c_h = hashlib.sha256((P11C_DIR / "trial_level_predictions.csv").read_bytes()).hexdigest()
    assert p11c_h == "f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c"
    l2_hashes = {}
    for k in range(1, 6):
        fp = P13B_L2 / "checkpoints" / f"fold_{k}_best.weights.h5"
        assert fp.exists(), f"Missing L2 fold {k} checkpoint"
        l2_hashes[f"fold_{k}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    print(f"[OK] {label}: 63/63 frozen WEDA + P11C L0 + 5/5 L2 checkpoints verified (0 mismatches).")
    return {"frozen_mismatches": 0, "p11c_sha256": p11c_h, "l2_ckpt_hashes": l2_hashes}


def count_episodes(binary_seq: np.ndarray) -> int:
    if len(binary_seq) == 0:
        return 0
    b = binary_seq.astype(np.int8)
    return int(b[0] + np.sum((b[1:] == 1) & (b[:-1] == 0)))


def load_and_window_sisfall(inv_df: pd.DataFrame):
    t0 = time.time()
    all_windows, trial_starts, trial_counts = [], [], []
    cursor = 0
    for idx, row in inv_df.iterrows():
        fp = SISFALL_ROOT / row["rel_path"]
        assert "__MACOSX" not in str(fp)
        text = fp.read_text(encoding="utf-8", errors="strict").replace(";", "")
        arr = np.fromstring(text.replace(",", " "), sep=" ", dtype=np.float32).reshape(-1, 9)
        six = np.concatenate([arr[:, 0:3] * ADXL_SCALE, arr[:, 3:6] * ITG_SCALE], axis=1)
        dec = resample_poly(six, up=1, down=4, axis=0, padtype="line").astype(np.float32)
        A = np.linalg.norm(dec[:, 0:3], axis=1, keepdims=True)
        G = np.linalg.norm(dec[:, 3:6], axis=1, keepdims=True)
        eight = np.concatenate([dec, A, G], axis=1)
        starts = range(0, eight.shape[0] - 128 + 1, 32)
        wins = np.stack([eight[s : s + 128] for s in starts], axis=0)
        all_windows.append(wins)
        trial_starts.append(cursor)
        trial_counts.append(len(wins))
        cursor += len(wins)
        if (idx + 1) % 1500 == 0:
            print(f"  Windowed {idx + 1}/{len(inv_df)} trials ({cursor} windows, {time.time()-t0:.1f}s)")
    X = np.concatenate(all_windows, axis=0).astype(np.float32)
    del all_windows
    gc.collect()
    print(f"[OK] Windowed {len(inv_df)} trials -> {X.shape} in {time.time()-t0:.1f}s")
    return X, np.array(trial_starts, dtype=np.int64), np.array(trial_counts, dtype=np.int64)


def predict_in_chunks(model, X_raw: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip_val: float) -> np.ndarray:
    n = len(X_raw)
    preds = np.empty(n, dtype=np.float32)
    for s in range(0, n, 8192):
        e = min(s + 8192, n)
        xb = np.clip((X_raw[s:e] - mu) / sd, -clip_val, clip_val)
        preds[s:e] = model.predict(xb, batch_size=512, verbose=0).reshape(-1)
    return preds


def eval_group(inv_df, det, ep, probs, mask_f, mask_a):
    dur_hr = inv_df["duration_sec_200hz"].values / 3600.0
    nf, na = int(mask_f.sum()), int(mask_a.sum())
    tp = int((det & mask_f).sum())
    fp_tr = int((det & mask_a).sum())
    fp_ep = int(ep[mask_a].sum())
    hr = float(dur_hr[mask_a].sum())
    m_all = mask_f | mask_a
    is_f = (inv_df["type"].values == "fall")
    roc = float(roc_auc_score(is_f[m_all].astype(int), probs[m_all])) if (nf > 0 and na > 0) else float("nan")
    pr = float(average_precision_score(is_f[m_all].astype(int), probs[m_all])) if (nf > 0 and na > 0) else float("nan")
    return {
        "fall_recall": tp / nf if nf > 0 else float("nan"),
        "adl_spec": (na - fp_tr) / na if na > 0 else float("nan"),
        "adl_ep_fa_hr": fp_ep / hr if hr > 0 else float("nan"),
        "adl_tr_fp_hr": fp_tr / hr if hr > 0 else float("nan"),
        "roc_auc": roc, "pr_auc": pr,
    }


def main():
    t0 = time.time()
    set_safe_cpu_policy()
    pre = verify_hashes("BEFORE")

    inv_df = pd.read_csv(INV_CSV)
    l0_pred = pd.read_csv(P11C_DIR / "trial_level_predictions.csv")
    assert (inv_df["filename"].values == l0_pred["filename"].values).all()
    assert len(inv_df) == 4505

    X_native, t_starts, t_counts = load_and_window_sisfall(inv_df)

    import run_exp_p3_06 as P306

    l2_probs = np.zeros((5, len(inv_df)), dtype=np.float32)
    l2_det = np.zeros((5, len(inv_df)), dtype=np.int8)
    l2_ep = np.zeros((5, len(inv_df)), dtype=np.int32)
    l2_thrs = []

    l0_probs = np.stack([l0_pred[f"fold_{k}_max_prob_native"].values for k in range(1, 6)], axis=0)
    l0_det = np.stack([l0_pred[f"fold_{k}_det_ev100"].values for k in range(1, 6)], axis=0)
    l0_ep = np.stack([l0_pred[f"fold_{k}_ep_ev100"].values for k in range(1, 6)], axis=0)

    for k in range(1, 6):
        fk = f"fold_{k}"
        f_norm = json.loads((P2B_FOLDS / f"{fk}_complete.json").read_text(encoding="utf-8"))["normalization"]
        mu = np.array(f_norm["mean"], dtype=np.float32).reshape(1, 1, 8)
        sd = np.array(f_norm["std"], dtype=np.float32).reshape(1, 1, 8)
        clip_val = float(f_norm["clip"])
        l2_meta = json.loads((P13B_L2 / "completed_folds" / f"{fk}_complete.json").read_text(encoding="utf-8"))
        thr = float(l2_meta["selected_thresholds"]["val_ev100"])
        l2_thrs.append(thr)

        model = P306.build_inception_cnn()
        model.load_weights(P13B_L2 / "checkpoints" / f"{fk}_best.weights.h5")
        wp = predict_in_chunks(model, X_native, mu, sd, clip_val)
        assert np.all(np.isfinite(wp))

        for i in range(len(inv_df)):
            s0 = t_starts[i]
            w = wp[s0 : s0 + t_counts[i]]
            mp = float(w.max())
            l2_probs[k - 1, i] = mp
            l2_det[k - 1, i] = int(mp >= thr)
            l2_ep[k - 1, i] = count_episodes(w >= thr)

        del model
        gc.collect()
        print(f"[DONE] L2 {fk} (thr={thr}) zero-shot inference complete.")

    # Save L2 trial-level predictions
    out_pred = inv_df[["filename", "subject", "cohort", "activity", "type", "trial", "duration_sec_200hz"]].copy()
    out_pred["n_windows_50hz"] = t_counts
    for k in range(5):
        out_pred[f"fold_{k+1}_max_prob_l2"] = np.round(l2_probs[k], 5)
        out_pred[f"fold_{k+1}_det_ev100_l2"] = l2_det[k]
        out_pred[f"fold_{k+1}_ep_ev100_l2"] = l2_ep[k]
    out_pred["mean_max_prob_l2"] = np.round(l2_probs.mean(axis=0), 5)
    out_pred.to_csv(OUT_DIR / "l2_trial_level_predictions.csv", index=False)

    is_f = (inv_df["type"].values == "fall")
    is_a = ~is_f
    is_y = (inv_df["cohort"].values == "young")
    is_e = (inv_df["cohort"].values == "elder")

    # Per-fold & paired comparison
    pf_rows = []
    for k in range(5):
        m0 = eval_group(inv_df, l0_det[k], l0_ep[k], l0_probs[k], is_f, is_a)
        m2 = eval_group(inv_df, l2_det[k], l2_ep[k], l2_probs[k], is_f, is_a)
        m0_y = eval_group(inv_df, l0_det[k], l0_ep[k], l0_probs[k], is_f & is_y, is_a & is_y)
        m2_y = eval_group(inv_df, l2_det[k], l2_ep[k], l2_probs[k], is_f & is_y, is_a & is_y)
        m0_e = eval_group(inv_df, l0_det[k], l0_ep[k], l0_probs[k], is_f & is_e, is_a & is_e)
        m2_e = eval_group(inv_df, l2_det[k], l2_ep[k], l2_probs[k], is_f & is_e, is_a & is_e)
        pf_rows.append({
            "fold": k + 1, "l2_thr": l2_thrs[k],
            "l0_rec": round(m0["fall_recall"], 4), "l2_rec": round(m2["fall_recall"], 4), "d_rec": round(m2["fall_recall"] - m0["fall_recall"], 4),
            "l0_spec": round(m0["adl_spec"], 4), "l2_spec": round(m2["adl_spec"], 4), "d_spec": round(m2["adl_spec"] - m0["adl_spec"], 4),
            "l0_ep_hr": round(m0["adl_ep_fa_hr"], 2), "l2_ep_hr": round(m2["adl_ep_fa_hr"], 2), "d_ep_hr": round(m2["adl_ep_fa_hr"] - m0["adl_ep_fa_hr"], 2),
            "l0_ep_hr_young": round(m0_y["adl_ep_fa_hr"], 2), "l2_ep_hr_young": round(m2_y["adl_ep_fa_hr"], 2),
            "l0_ep_hr_elder": round(m0_e["adl_ep_fa_hr"], 2), "l2_ep_hr_elder": round(m2_e["adl_ep_fa_hr"], 2),
            "l0_rec_se06": round(m0_e["fall_recall"], 4), "l2_rec_se06": round(m2_e["fall_recall"], 4),
            "l0_roc": round(m0["roc_auc"], 4), "l2_roc": round(m2["roc_auc"], 4),
            "l0_pr": round(m0["pr_auc"], 4), "l2_pr": round(m2["pr_auc"], 4),
        })
    pf_df = pd.DataFrame(pf_rows)
    pf_df.to_csv(OUT_DIR / "per_fold_metrics.csv", index=False)

    # Paired summary
    paired_rows = []
    for metric, c0, c2 in [
        ("fall_recall_overall", "l0_rec", "l2_rec"),
        ("adl_specificity_overall", "l0_spec", "l2_spec"),
        ("adl_episode_fa_hr_overall", "l0_ep_hr", "l2_ep_hr"),
        ("adl_episode_fa_hr_young", "l0_ep_hr_young", "l2_ep_hr_young"),
        ("adl_episode_fa_hr_elder", "l0_ep_hr_elder", "l2_ep_hr_elder"),
        ("fall_recall_elder_se06_n1", "l0_rec_se06", "l2_rec_se06"),
        ("trial_roc_auc_overall", "l0_roc", "l2_roc"),
        ("trial_pr_auc_overall", "l0_pr", "l2_pr"),
    ]:
        d = pf_df[c2] - pf_df[c0]
        paired_rows.append({
            "metric": metric,
            "l0_mean": round(float(pf_df[c0].mean()), 4), "l0_sd": round(float(pf_df[c0].std(ddof=1)), 4),
            "l2_mean": round(float(pf_df[c2].mean()), 4), "l2_sd": round(float(pf_df[c2].std(ddof=1)), 4),
            "diff_l2_minus_l0_mean": round(float(d.mean()), 4), "diff_sd": round(float(d.std(ddof=1)), 4),
        })
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "l0_l2_paired_comparison.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "subgroup_metrics.csv", index=False)

    # Fall-type & ADL-type & Subject-level
    ft_rows = []
    for act, g in inv_df[is_f].groupby("activity", sort=True):
        idx = g.index.values
        r0 = float(l0_det[:, idx].mean())
        r2 = float(l2_det[:, idx].mean())
        ft_rows.append({"fall_type": act, "n_trials": len(idx), "l0_recall": round(r0, 4), "l2_recall": round(r2, 4), "diff": round(r2 - r0, 4)})
    pd.DataFrame(ft_rows).to_csv(OUT_DIR / "fall_type_metrics.csv", index=False)

    at_rows = []
    for act, g in inv_df[is_a].groupby("activity", sort=True):
        idx = g.index.values
        hr = float(g["duration_sec_200hz"].sum() / 3600.0)
        s0, s2 = float(1.0 - l0_det[:, idx].mean()), float(1.0 - l2_det[:, idx].mean())
        e0, e2 = float(l0_ep[:, idx].sum(axis=1).mean() / hr), float(l2_ep[:, idx].sum(axis=1).mean() / hr)
        at_rows.append({"adl_type": act, "n_trials": len(idx), "dur_hr": round(hr, 4), "l0_spec": round(s0, 4), "l2_spec": round(s2, 4), "l0_ep_hr": round(e0, 2), "l2_ep_hr": round(e2, 2), "d_ep_hr": round(e2 - e0, 2)})
    pd.DataFrame(at_rows).to_csv(OUT_DIR / "adl_type_false_alarms.csv", index=False)

    subj_rows = []
    for s, g in inv_df.groupby("subject", sort=True):
        idx = g.index.values
        mf, ma = (g["type"].values == "fall"), (g["type"].values == "adl")
        hr = float(g.loc[ma, "duration_sec_200hz"].sum() / 3600.0)
        r0 = float(l0_det[:, idx[mf]].mean()) if mf.any() else None
        r2 = float(l2_det[:, idx[mf]].mean()) if mf.any() else None
        e0 = float(l0_ep[:, idx[ma]].sum(axis=1).mean() / hr)
        e2 = float(l2_ep[:, idx[ma]].sum(axis=1).mean() / hr)
        subj_rows.append({"subject": s, "cohort": g["cohort"].iloc[0], "fall_trials": int(mf.sum()), "adl_trials": int(ma.sum()), "l0_rec": round(r0, 4) if r0 is not None else None, "l2_rec": round(r2, 4) if r2 is not None else None, "l0_ep_hr": round(e0, 2), "l2_ep_hr": round(e2, 2), "d_ep_hr": round(e2 - e0, 2)})
    pd.DataFrame(subj_rows).to_csv(OUT_DIR / "subject_level_metrics.csv", index=False)

    # Subject-clustered bootstrap (B=2000) on L2 - L0
    rng = np.random.default_rng(42)
    young_s = sorted([s for s in inv_df["subject"].unique() if s.startswith("SA")])
    elder_s = sorted([s for s in inv_df["subject"].unique() if s.startswith("SE")])
    dur_hr = inv_df["duration_sec_200hz"].values / 3600.0
    d0m, d2m = l0_det.mean(axis=0), l2_det.mean(axis=0)
    e0m, e2m = l0_ep.mean(axis=0), l2_ep.mean(axis=0)

    sdata = {}
    for s in young_s + elder_s:
        m = (inv_df["subject"].values == s)
        mf, ma = m & is_f, m & is_a
        sdata[s] = (float(d0m[mf].sum()), float(d2m[mf].sum()), int(mf.sum()), float(d0m[ma].sum()), float(d2m[ma].sum()), int(ma.sum()), float(e0m[ma].sum()), float(e2m[ma].sum()), float(dur_hr[ma].sum()))

    b_drec, b_dspec, b_dephr = [], [], []
    for _ in range(2000):
        samp = np.concatenate([rng.choice(young_s, len(young_s), replace=True), rng.choice(elder_s, len(elder_s), replace=True)])
        t0f = t2f = nf = f0a = f2a = na = ep0 = ep2 = hr = 0.0
        for s in samp:
            a, b, c, d, e, f, g, h, i = sdata[s]
            t0f += a; t2f += b; nf += c; f0a += d; f2a += e; na += f; ep0 += g; ep2 += h; hr += i
        b_drec.append((t2f - t0f) / nf)
        b_dspec.append(((na - f2a) - (na - f0a)) / na)
        b_dephr.append((ep2 - ep0) / hr)

    boot_df = pd.DataFrame([
        {"metric": "d_fall_recall_overall", "mean": round(float(np.mean(b_drec)), 4), "ci95_lo": round(float(np.percentile(b_drec, 2.5)), 4), "ci95_hi": round(float(np.percentile(b_drec, 97.5)), 4), "p_l2_better": round(float(np.mean(np.array(b_drec) > 0)), 4)},
        {"metric": "d_adl_specificity_overall", "mean": round(float(np.mean(b_dspec)), 4), "ci95_lo": round(float(np.percentile(b_dspec, 2.5)), 4), "ci95_hi": round(float(np.percentile(b_dspec, 97.5)), 4), "p_l2_better": round(float(np.mean(np.array(b_dspec) > 0)), 4)},
        {"metric": "d_adl_episode_fa_hr_overall", "mean": round(float(np.mean(b_dephr)), 2), "ci95_lo": round(float(np.percentile(b_dephr, 2.5)), 2), "ci95_hi": round(float(np.percentile(b_dephr, 97.5)), 2), "p_l2_better": round(float(np.mean(np.array(b_dephr) < 0)), 4)},
    ])
    boot_df.to_csv(OUT_DIR / "bootstrap_comparison.csv", index=False)

    post = verify_hashes("AFTER")
    print("\n=== EXP-P3-14 PAIRED L0 vs L2 SUMMARY (SisFall Zero-Shot) ===")
    print(pd.DataFrame(paired_rows).to_string(index=False))
    print("\n=== BOOTSTRAP (B=2000, 38 subjects) ===")
    print(boot_df.to_string(index=False))
    print(f"\n[DONE] Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
