"""EXP-P3-13B — Controlled Training: Activity Diversity & Hard-Negative Mining.

Executes the approved EXP-P3-13A 4-arm x 5-fold experiment on frozen InceptionLite_L1:
- L0: Original uniform ADL sampling
- L1: Activity-balanced ADL sampling (inverse-sqrt, capped [0.50, 2.00], mean=1.0)
- L2: Training-only hard-negative mining (top 10%, <=5/rec, 1.75x, mean=1.0)
- L3: Combined L1 + L2 (capped [0.50, 2.50], mean=1.0)

Strictly preserves:
- InceptionLite_L1 (24,929 params), Strategy C2, L1 overlap-weighted BCE, 5 frozen folds
- Safe CPU policy (intra=6, inter=1, BELOW_NORMAL), fresh subprocess per (arm, fold), low-RAM abort
- Zero modification to existing baselines, checkpoints, or SisFall.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "environment"))
sys.path.insert(0, str(ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_03"))
sys.path.insert(0, str(ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"))

import phase2b_runner as R  # noqa: E402
import run_exp_p3_03 as P303  # noqa: E402
import run_exp_p3_06 as P306  # noqa: E402

SHARED_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "shared_subject_folds.json"
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
P06_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"
OUT_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_13b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARMS = ["L0", "L1", "L2", "L3"]
EXPECTED_P06_CKPTS = {
    1: "60e504b69185b48d608ca79e5544e121f9a63ce823f2488383f9b36a707e46d9",
    2: "6cb4962282b1c68e144e8efe57be65e38c7fa342c3323c65d2d08af22dd964c9",
    3: "e31648d509792adfb5b1b812d676e28b636080a31a6cbbaacc1983d16f46723a",
    4: "d516d8e147ab9c5fd8e0a1d623affb54900bf29ab73ff2dba97472ff91384c16",
    5: "96d83962d1b5800d35967e9e097af5e80548959621d8ec5c4545f446c8d8b3c4",
}


def verify_p06_ckpt(fold_idx: int) -> Path:
    fp = P06_DIR / "checkpoints" / f"fold_{fold_idx}_best.weights.h5"
    act = hashlib.sha256(fp.read_bytes()).hexdigest()
    assert act == EXPECTED_P06_CKPTS[fold_idx], f"EXP-P3-06 Fold {fold_idx} ckpt hash mismatch!"
    return fp


def compute_neg_weights(arm: str, fold_idx: int, X_tr_raw_norm: np.ndarray, y_tr_raw: np.ndarray, act_tr: np.ndarray, tid_tr: np.ndarray):
    """Compute inner_train-only ADL weight multipliers (mean=1.0 on y==0) + audit info."""
    adl_idx = np.where(y_tr_raw == 0)[0]
    w_act = np.ones(len(adl_idx), dtype=np.float32)
    w_hn = np.ones(len(adl_idx), dtype=np.float32)
    hn_audit = []

    if arm in ("L1", "L3"):
        acts = act_tr[adl_idx]
        uniq, cnts = np.unique(acts, return_counts=True)
        med = float(np.median(cnts))
        act_map = {a: float(np.clip(np.sqrt(med / c), 0.50, 2.00)) for a, c in zip(uniq, cnts)}
        w_act = np.array([act_map[a] for a in acts], dtype=np.float32)

    if arm in ("L2", "L3"):
        ckpt_fp = verify_p06_ckpt(fold_idx)
        miner = P306.build_inception_cnn()
        miner.load_weights(ckpt_fp)
        p_adl = miner.predict(X_tr_raw_norm[adl_idx], batch_size=256, verbose=0).ravel()
        del miner
        gc.collect()

        thr_p90 = float(np.percentile(p_adl, 90))
        cand_local = np.where(p_adl >= thr_p90)[0]
        # Cap at <=5 boosted windows per recording (highest-scoring first)
        order = cand_local[np.argsort(-p_adl[cand_local])]
        rec_cnt = {}
        selected_local = []
        for loc in order:
            tid = str(tid_tr[adl_idx[loc]])
            if rec_cnt.get(tid, 0) < 5:
                rec_cnt[tid] = rec_cnt.get(tid, 0) + 1
                selected_local.append(loc)
        w_hn[selected_local] = 1.75
        sel_acts = act_tr[adl_idx[selected_local]]
        u_a, c_a = np.unique(sel_acts, return_counts=True)
        for a, c in zip(u_a, c_a):
            hn_audit.append({
                "arm": arm, "fold": fold_idx, "activity": str(a),
                "n_selected_hn": int(c), "p90_threshold_tr_optimistic": round(thr_p90, 5),
                "training_optimistic": True, "ckpt_sha256": EXPECTED_P06_CKPTS[fold_idx][:16],
            })

    if arm == "L0":
        w_final = np.ones(len(adl_idx), dtype=np.float32)
    elif arm == "L1":
        w_final = w_act / float(w_act.mean())
    elif arm == "L2":
        w_final = w_hn / float(w_hn.mean())
    else:  # L3
        w_comb = np.clip(w_act * w_hn, 0.50, 2.50)
        w_final = w_comb / float(w_comb.mean())

    full_mult = np.ones(len(y_tr_raw), dtype=np.float32)
    full_mult[adl_idx] = w_final
    stats = {
        "arm": arm, "fold": fold_idx, "n_adl_raw": int(len(adl_idx)), "n_fall_raw": int((y_tr_raw == 1).sum()),
        "w_neg_min": round(float(w_final.min()), 4), "w_neg_max": round(float(w_final.max()), 4),
        "w_neg_mean": round(float(w_final.mean()), 6), "n_hn_boosted": int(np.sum(w_hn > 1.0)),
    }
    return full_mult, stats, hn_audit


def run_single(arm: str, fold_idx: int, intra: int, inter: int, resume: bool):
    arm_dir = OUT_DIR / arm
    ckpt_dir = arm_dir / "checkpoints"
    done_dir = arm_dir / "completed_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    marker = done_dir / f"fold_{fold_idx}_complete.json"
    if resume and marker.is_file():
        print(f"[SKIP] {arm} Fold {fold_idx} already complete.")
        return

    P303.verify_frozen_artifacts()
    R.configure_safe_local_cpu(intra_threads=intra, inter_threads=inter, below_normal=True)
    import tensorflow as tf
    from tensorflow.keras import callbacks

    cfg = json.loads((ROOT / "configs" / "strategy_c2.json").read_text(encoding="utf-8"))
    folds_meta = json.loads(SHARED_FOLDS.read_text(encoding="utf-8"))
    folds_meta = folds_meta.get("folds", folds_meta)
    fmeta = folds_meta[str(fold_idx)]
    seed = int(cfg["reproducibility"]["seed"])
    fold_seed = seed + 100 * fold_idx

    print(f"=== EXP-P3-13B | Arm={arm} | Fold={fold_idx} | Free RAM={psutil.virtual_memory().available/1e9:.2f} GB ===")
    X = np.load(EA_CACHE / "X_c2.npy")
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    trials_df = pd.read_pickle(EA_CACHE / "trials_c2.pkl")

    y = mc["true_label"].to_numpy(dtype=np.int32)
    groups = mc["subject_id"].to_numpy(dtype=np.int32)
    overlaps = mc["overlap_frac"].to_numpy(dtype=np.float32)

    in_tr_mask = np.isin(groups, fmeta["inner_train_subjects"])
    in_val_mask = np.isin(groups, fmeta["inner_val_subjects"])
    out_te_mask = np.isin(groups, fmeta["outer_test_subjects"])
    assert not np.any(in_tr_mask & in_val_mask) and not np.any(in_tr_mask & out_te_mask) and not np.any(in_val_mask & out_te_mask)

    aug_cfg, tr_cfg = cfg["augmentation"], cfg["training"]
    clip_val = float(cfg["preprocessing"]["clip_std"])
    n_rep = 1 + int(aug_cfg["n_aug_per_window"])

    X_tr_raw = X[in_tr_mask].copy()
    y_tr_raw = y[in_tr_mask].copy()
    X_tr_aug, y_tr_aug = R.augment_set_inplace_alloc(X_tr_raw, y_tr_raw, aug_cfg, np.random.default_rng(seed + fold_idx))
    ov_tr_aug = np.tile(overlaps[in_tr_mask], n_rep).astype(np.float32)
    X_val, y_val = X[in_val_mask].copy(), y[in_val_mask]
    X_te, y_te = X[out_te_mask].copy(), y[out_te_mask]
    del X
    gc.collect()

    mu = X_tr_aug.mean(axis=(0, 1)).astype(np.float32)
    sd = np.where(X_tr_aug.std(axis=(0, 1)) == 0.0, 1e-6, X_tr_aug.std(axis=(0, 1))).astype(np.float32)
    X_tr_raw_norm = np.clip((X_tr_raw - mu) / sd, -clip_val, clip_val)
    del X_tr_raw
    X_tr_aug -= mu; X_tr_aug /= sd; np.clip(X_tr_aug, -clip_val, clip_val, out=X_tr_aug)
    X_val -= mu; X_val /= sd; np.clip(X_val, -clip_val, clip_val, out=X_val)
    X_te -= mu; X_te /= sd; np.clip(X_te, -clip_val, clip_val, out=X_te)

    act_tr = mc.loc[in_tr_mask, "activity"].to_numpy()
    tid_tr = mc.loc[in_tr_mask, "trial_id"].to_numpy()
    neg_mult_raw, samp_stats, hn_audit = compute_neg_weights(arm, fold_idx, X_tr_raw_norm, y_tr_raw, act_tr, tid_tr)
    del X_tr_raw_norm
    neg_mult_aug = np.tile(neg_mult_raw, n_rep).astype(np.float32)

    n_pos, n_neg = max(int(y_tr_aug.sum()), 1), max(int((y_tr_aug == 0).sum()), 1)
    sw_tr = np.ones(len(y_tr_aug), dtype=np.float32)
    sw_tr[y_tr_aug == 0] = (len(y_tr_aug) / (2.0 * n_neg)) * neg_mult_aug[y_tr_aug == 0]
    sw_tr[y_tr_aug == 1] = (len(y_tr_aug) / (2.0 * n_pos)) * np.clip(ov_tr_aug[y_tr_aug == 1], 0.30, 1.00)

    tf.keras.backend.clear_session()
    R.set_all_seeds(fold_seed, enable_tf_det=bool(cfg["reproducibility"]["tf_op_determinism"]))
    model = P306.build_inception_cnn(lr=float(tr_cfg["learning_rate"]))
    n_params = int(model.count_params())

    ckpt_path = ckpt_dir / f"fold_{fold_idx}_best.weights.h5"
    res_cb = R.make_resource_callback(f"{arm}-F{fold_idx}")

    t_tr0 = time.perf_counter()
    hist = model.fit(
        X_tr_aug, y_tr_aug, sample_weight=sw_tr,
        epochs=int(tr_cfg["max_epochs"]), batch_size=int(tr_cfg["batch_size"]),
        validation_data=(X_val, y_val),
        callbacks=[
            callbacks.EarlyStopping(monitor="val_loss", patience=int(tr_cfg["early_stopping_patience"]), restore_best_weights=True),
            callbacks.ModelCheckpoint(filepath=str(ckpt_path), monitor="val_loss", save_best_only=True, save_weights_only=True),
            res_cb,
        ],
        verbose=0,
    )
    train_sec = round(time.perf_counter() - t_tr0, 2)
    int8_kb = P306.export_int8_tflite_size(model, X_tr_aug[:200], ckpt_dir / f"fold_{fold_idx}_int8.tflite")

    del X_tr_aug, y_tr_aug, sw_tr, ov_tr_aug
    gc.collect()
    if res_cb.aborted_low_ram:
        raise MemoryError(f"Aborted {arm} Fold {fold_idx} due to low RAM.")

    val_losses = [float(v) for v in hist.history["val_loss"]]
    best_epoch = int(np.argmin(val_losses) + 1)
    val_prob = model.predict(X_val, batch_size=256, verbose=0).ravel().astype(np.float64)
    te_prob = model.predict(X_te, batch_size=256, verbose=0).ravel().astype(np.float64)
    assert np.all(np.isfinite(te_prob)), "Non-finite predictions!"

    val_df = mc.loc[in_val_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label", "peak_A"]].copy()
    te_df = mc.loc[out_te_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label", "peak_A"]].copy()
    val_trials = trials_df[trials_df["subject_id"].isin(fmeta["inner_val_subjects"])].copy()
    te_trials = trials_df[trials_df["subject_id"].isin(fmeta["outer_test_subjects"])].copy()

    sel_thrs, _ = R.select_val_thresholds(y_val, val_prob)
    ev100_thr, ev100_met = P303.select_ev100_thr(val_df, val_trials, val_prob)
    sel_thrs["val_ev100"] = ev100_thr

    outer_metrics = {k: P303.eval_full(te_df, te_trials, te_prob, v) for k, v in sel_thrs.items()}

    oof_out = te_df.copy()
    oof_out["arm"] = arm
    oof_out["outer_fold"] = fold_idx
    oof_out["predicted_probability"] = te_prob
    for k, v in sel_thrs.items():
        oof_out[f"thr_{k}"] = v
        oof_out[f"pred_{k}"] = (te_prob >= v).astype(int)
    oof_out.to_csv(done_dir / f"fold_{fold_idx}_oof.csv", index=False)

    payload = {
        "arm": arm, "fold": fold_idx, "fold_seed": fold_seed, "model_params": n_params,
        "int8_tflite_kb": int8_kb, "best_epoch": best_epoch, "epochs_run": len(val_losses),
        "best_val_loss": round(float(min(val_losses)), 5), "train_sec": train_sec,
        "selected_thresholds": sel_thrs, "ev100_met": bool(ev100_met),
        "outer_metrics": outer_metrics, "sampling_stats": samp_stats, "hn_audit": hn_audit,
        "history": {"loss": [round(float(x), 5) for x in hist.history["loss"]], "val_loss": [round(float(x), 5) for x in val_losses]},
    }
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ev = outer_metrics["val_ev100"]
    print(f"[DONE] {arm} F{fold_idx} | ep={best_epoch}/{len(val_losses)} ({train_sec}s) | PR={ev['pr_auc']:.4f} | ev100 EvRec={ev['event_recall']:.4f} Ep/hr={ev['pure_adl_ep_per_hr']:.2f} | INT8={int8_kb}KB")


def aggregate_all():
    P303.verify_frozen_artifacts()
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    trials_df = pd.read_pickle(EA_CACHE / "trials_c2.pkl")

    per_fold_rows, pooled_rows, samp_rows, hn_rows, hist_rows, low_e_rows, comp_rows = [], [], [], [], [], [], []
    for arm in ARMS:
        done_dir = OUT_DIR / arm / "completed_folds"
        oofs = []
        for fidx in range(1, 6):
            d = json.loads((done_dir / f"fold_{fidx}_complete.json").read_text(encoding="utf-8"))
            samp_rows.append(d["sampling_stats"])
            hn_rows.extend(d["hn_audit"])
            for ep_i, (tl, vl) in enumerate(zip(d["history"]["loss"], d["history"]["val_loss"]), 1):
                hist_rows.append({"arm": arm, "fold": fidx, "epoch": ep_i, "train_loss": tl, "val_loss": vl})
            for pol in ["val_ev100", "val_f1_max"]:
                m = d["outer_metrics"][pol]
                per_fold_rows.append({
                    "arm": arm, "fold": fidx, "policy": pol, "threshold": d["selected_thresholds"][pol],
                    "pr_auc": round(m["pr_auc"], 4), "roc_auc": round(m["roc_auc"], 4),
                    "event_recall": round(m["event_recall"], 4), "events_detected": m["events_detected"], "events_total": m["events_total"],
                    "precision": round(m["precision"], 4), "f1": round(m["f1"], 4), "f2": round(m["f2"], 4),
                    "pure_adl_ep_hr": round(m["pure_adl_ep_per_hr"], 2), "fa_sec_per_hr": round(m["pure_adl_fa_sec_per_hr"], 2),
                    "mean_latency_sec": m.get("latency_median_sec"),
                    "best_epoch": d["best_epoch"], "train_sec": d["train_sec"], "int8_tflite_kb": d["int8_tflite_kb"],
                })
            oofs.append(pd.read_csv(done_dir / f"fold_{fidx}_oof.csv"))

        oof_all = pd.concat(oofs, ignore_index=True)
        oof_all.to_csv(OUT_DIR / arm / "pooled_oof_predictions.csv", index=False)

        for pol in ["val_ev100", "val_f1_max"]:
            # Pooled evaluation using fold-specific binary predictions
            m_pool = P303.eval_full(oof_all, trials_df, oof_all["predicted_probability"].to_numpy(), 0.5, precomputed_pred=oof_all[f"pred_{pol}"].to_numpy()) if "precomputed_pred" in P303.eval_full.__code__.co_varnames else None
            # Compute exact pooled metrics directly from oof_all[f"pred_{pol}"]
            y_true = oof_all["true_label"].to_numpy()
            y_prob = oof_all["predicted_probability"].to_numpy()
            y_pred = oof_all[f"pred_{pol}"].to_numpy()
            from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, fbeta_score
            pr = float(average_precision_score(y_true, y_prob))
            roc = float(roc_auc_score(y_true, y_prob))
            prec = float(precision_score(y_true, y_pred, zero_division=0))
            f1 = float(f1_score(y_true, y_pred, zero_division=0))
            f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))

            # Event recall & pure-ADL ep/hr & FA duration/hr
            pf_sub = [r for r in per_fold_rows if r["arm"] == arm and r["policy"] == pol]
            ev_det = sum(r["events_detected"] for r in pf_sub)
            ev_tot = sum(r["events_total"] for r in pf_sub)
            adl_mask = (oof_all["is_fall_folder"] == False)
            fa_win_adl = int(y_pred[adl_mask].sum())
            # Pure-ADL total duration from trials_df
            adl_hr = float(trials_df.loc[trials_df["is_fall_folder"] == False, "duration_sec"].sum() / 3600.0) if "duration_sec" in trials_df.columns else 1.0
            fa_dur_sec_hr = round((fa_win_adl * 0.64) / adl_hr, 2)
            mean_ep_hr = round(float(np.mean([r["pure_adl_ep_hr"] for r in pf_sub])), 2)
            sd_ep_hr = round(float(np.std([r["pure_adl_ep_hr"] for r in pf_sub], ddof=1)), 2)

            pooled_rows.append({
                "arm": arm, "policy": pol, "pooled_pr_auc": round(pr, 4), "pooled_roc_auc": round(roc, 4),
                "pooled_event_recall": round(ev_det / ev_tot, 4), "events_detected": ev_det, "events_total": ev_tot,
                "pooled_precision": round(prec, 4), "pooled_f1": round(f1, 4), "pooled_f2": round(f2, 4),
                "mean_pure_adl_ep_hr": mean_ep_hr, "sd_pure_adl_ep_hr": sd_ep_hr,
                "fa_duration_sec_per_adl_hr": fa_dur_sec_hr,
            })

            # Low-energy fall comparison (window-level peak_A < 20 and F06/F08)
            fall_o = oof_all[oof_all["true_label"] == 1]
            le_m = fall_o["peak_A"] < 20.0
            f06_m = fall_o["activity"] == "F06"
            f08_m = fall_o["activity"] == "F08"
            low_e_rows.append({
                "arm": arm, "policy": pol,
                "low_e_lt20_win_recall": round(float(fall_o.loc[le_m, f"pred_{pol}"].mean()), 4),
                "f06_win_recall": round(float(fall_o.loc[f06_m, f"pred_{pol}"].mean()), 4),
                "f08_win_recall": round(float(fall_o.loc[f08_m, f"pred_{pol}"].mean()), 4),
            })

        comp_rows.append({
            "arm": arm, "model_params": 24929,
            "int8_tflite_kb_mean": round(float(np.mean([r["int8_tflite_kb"] for r in per_fold_rows if r["arm"] == arm and r["policy"] == "val_ev100"])), 2),
            "ev100_pr_auc": [r["pooled_pr_auc"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_ev100"][0],
            "ev100_event_recall": [r["pooled_event_recall"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_ev100"][0],
            "ev100_ep_hr": [r["mean_pure_adl_ep_hr"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_ev100"][0],
            "f1_event_recall": [r["pooled_event_recall"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_f1_max"][0],
            "f1_f1": [r["pooled_f1"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_f1_max"][0],
            "f1_ep_hr": [r["mean_pure_adl_ep_hr"] for r in pooled_rows if r["arm"] == arm and r["policy"] == "val_f1_max"][0],
        })

    pd.DataFrame(per_fold_rows).to_csv(OUT_DIR / "per_fold_metrics.csv", index=False)
    pd.DataFrame(pooled_rows).to_csv(OUT_DIR / "pooled_metrics.csv", index=False)
    pd.DataFrame(samp_rows).to_csv(OUT_DIR / "sampling_statistics.csv", index=False)
    pd.DataFrame(hn_rows).to_csv(OUT_DIR / "hard_negative_selection_audit.csv", index=False)
    pd.DataFrame(low_e_rows).to_csv(OUT_DIR / "low_energy_fall_comparison.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(OUT_DIR / "training_history.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "model_comparison.csv", index=False)

    print("\n=== EXP-P3-13B MODEL COMPARISON ===")
    print(pd.DataFrame(comp_rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--intra", type=int, default=6)
    ap.add_argument("--inter", type=int, default=1)
    args = ap.parse_args()

    if args.all:
        for arm in ARMS:
            for fidx in range(1, 6):
                cmd = [sys.executable, __file__, "--arm", arm, "--fold", str(fidx), "--intra", str(args.intra), "--inter", str(args.inter)]
                r = subprocess.run(cmd, check=True)
        aggregate_all()
    elif args.aggregate:
        aggregate_all()
    else:
        run_single(args.arm, args.fold, args.intra, args.inter, args.resume)


if __name__ == "__main__":
    main()
