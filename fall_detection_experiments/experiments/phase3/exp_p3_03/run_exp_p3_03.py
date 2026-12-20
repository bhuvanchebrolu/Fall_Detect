"""EXP-P3-03: Loss Function Experiment (Overlap-Weighted BCE, Focal, Overlap-Weighted Focal, Mild Pos-Weight).

Strictly preserves:
- Exact original 1D-CNN (29,185 params)
- Exact Strategy C2 preprocessing (from frozen _cache) and frozen 5-fold nested splits
- Exact augmentation (inner_train only), normalization (inner_train augmented only), seeds, EarlyStopping (inner_val)
- Safe CPU policy (intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS) + low-RAM abort
- Zero modification to Phase 2B, configs, baseline, firmware, or model header.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "environment"))
import phase2b_runner as R  # noqa: E402

EXP2B_C2 = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2"
SHARED_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "shared_subject_folds.json"
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
FROZEN_HASHES = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_03"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = {
    "L1_overlap_weighted_bce": {
        "loss": "binary_crossentropy",
        "use_inv_freq": True,
        "use_overlap_weight": True,
        "pos_weight_fixed": None,
        "focal_gamma": None,
        "focal_alpha": None,
        "desc": "BCE with inverse-frequency base weight multiplied by window overlap_frac on positive windows",
    },
    "L2_focal": {
        "loss": "binary_focal_crossentropy",
        "use_inv_freq": False,
        "use_overlap_weight": False,
        "pos_weight_fixed": None,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "desc": "BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.75, gamma=2.0), uniform sample weights",
    },
    "L3_overlap_weighted_focal": {
        "loss": "binary_focal_crossentropy",
        "use_inv_freq": False,
        "use_overlap_weight": True,
        "pos_weight_fixed": None,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "desc": "BinaryFocalCrossentropy(alpha=0.75, gamma=2.0) with positive sample_weight = overlap_frac",
    },
    "L4_mild_pos_weight_overlap": {
        "loss": "binary_crossentropy",
        "use_inv_freq": False,
        "use_overlap_weight": True,
        "pos_weight_fixed": 1.5,
        "focal_gamma": None,
        "focal_alpha": None,
        "desc": "BCE with mild positive weight (1.5x * overlap_frac) vs 1.0x negative weight",
    },
}

THR_GRID_EV = np.round(np.arange(0.15, 0.96, 0.025), 4)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_artifacts():
    manifest = json.loads(FROZEN_HASHES.read_text(encoding="utf-8"))
    for rel, h0 in manifest.items():
        p = ROOT / rel
        if not p.is_file() or sha256_file(p).lower() != h0.lower():
            raise RuntimeError(f"Frozen artifact mismatch: {rel}")
    return len(manifest)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def eval_full(df: pd.DataFrame, trials_df: pd.DataFrame, prob: np.ndarray, thr: float) -> dict:
    y = df["true_label"].to_numpy(dtype=np.int32)
    pred = (prob >= thr).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)
    pr_auc = float(average_precision_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")
    roc_auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")

    d = df[["trial_id", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    d["pred"] = pred
    d = d.sort_values(["trial_id", "window_t0"])
    tr_map = trials_df.set_index("trial_id")

    adl_dur_sec = float(trials_df.loc[~trials_df["is_fall_folder"], "duration_sec"].sum())
    adl_hr = adl_dur_sec / 3600.0
    adl_ep, adl_fp_win, adl_fa_dur_sec, bnd_fp_win = 0, 0, 0.0, 0
    ev_tot, ev_det, lats = 0, 0, []

    for tid, g in d.groupby("trial_id", sort=False):
        tr = tr_map.loc[tid]
        pr_arr = g["pred"].to_numpy(dtype=np.int32)
        y_arr = g["true_label"].to_numpy(dtype=np.int32)
        if not bool(tr["is_fall_folder"]):
            adl_fp_win += int(pr_arr.sum())
            if pr_arr.any():
                diff = np.diff(np.concatenate(([0], pr_arr, [0])))
                starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
                adl_ep += len(starts)
                t0s, t1s = g["window_t0"].to_numpy(), g["window_t1"].to_numpy()
                for s, e in zip(starts, ends):
                    adl_fa_dur_sec += float(t1s[e - 1] - t0s[s])
        else:
            bnd_fp_win += int(((y_arr == 0) & (pr_arr == 1)).sum())
            if bool(tr["has_annotated_fall_event"]):
                ev_tot += 1
                hits = np.where((y_arr == 1) & (pr_arr == 1))[0]
                if len(hits) > 0:
                    ev_det += 1
                    lats.append(float(g["window_t1"].iloc[hits[0]] - float(tr["fall_start"])))

    return {
        "threshold": float(thr),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "recall": float(rec), "precision": float(prec), "f1": float(f1), "f2": float(f2),
        "pr_auc": pr_auc, "roc_auc": roc_auc,
        "events_total": int(ev_tot), "events_detected": int(ev_det), "events_missed": int(ev_tot - ev_det),
        "event_recall": float(ev_det / max(ev_tot, 1)),
        "pure_adl_fp_win": int(adl_fp_win), "fall_bnd_fp_win": int(bnd_fp_win),
        "pure_adl_episodes": int(adl_ep),
        "pure_adl_ep_per_hr": float(adl_ep / adl_hr) if adl_hr > 0 else float("nan"),
        "pure_adl_fa_sec_per_hr": float(adl_fa_dur_sec / adl_hr) if adl_hr > 0 else float("nan"),
        "latency_median_sec": float(np.median(lats)) if lats else float("nan"),
        "brier": float(brier_score_loss(y, prob)),
        "ece": compute_ece(y, prob, 10),
    }


def select_ev100_thr(val_df: pd.DataFrame, val_trials: pd.DataFrame, val_prob: np.ndarray) -> tuple[float, bool]:
    cands = [(float(t), eval_full(val_df, val_trials, val_prob, float(t))) for t in THR_GRID_EV]
    feas = [c for c in cands if c[1]["event_recall"] >= 1.0 - 1e-12]
    met = len(feas) > 0
    pool = feas if met else cands
    if met:
        pool.sort(key=lambda c: (c[1]["pure_adl_ep_per_hr"], c[1]["pure_adl_fa_sec_per_hr"], -c[1]["f1"], c[1]["latency_median_sec"]))
    else:
        pool.sort(key=lambda c: (-c[1]["event_recall"], c[1]["pure_adl_ep_per_hr"], -c[1]["f1"]))
    return pool[0][0], met


def build_cnn_with_loss(vcfg: dict, lr: float):
    import tensorflow as tf
    m = R.build_original_cnn(lr=lr)
    if vcfg["loss"] == "binary_crossentropy":
        loss_obj = "binary_crossentropy"
    elif vcfg["loss"] == "binary_focal_crossentropy":
        loss_obj = tf.keras.losses.BinaryFocalCrossentropy(
            apply_class_balancing=True,
            alpha=float(vcfg["focal_alpha"]),
            gamma=float(vcfg["focal_gamma"]),
        )
    else:
        raise ValueError(vcfg["loss"])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss_obj, metrics=["accuracy"])
    assert m.count_params() == 29185
    return m


def run_single_fold(variant: str, fold_idx: int, intra: int, inter: int, resume: bool):
    vcfg = VARIANTS[variant]
    cfg = json.loads((ROOT / "configs" / "strategy_c2.json").read_text(encoding="utf-8"))
    folds_meta = json.loads(SHARED_FOLDS.read_text(encoding="utf-8"))
    folds_meta = folds_meta.get("folds", folds_meta)
    fmeta = folds_meta[str(fold_idx)]

    seed = int(cfg["reproducibility"]["seed"])
    fold_seed = seed + 100 * fold_idx
    fp_payload = {"variant": variant, "vcfg": vcfg, "c2_cfg": cfg, "fmeta": fmeta, "fold_seed": fold_seed}
    fold_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode()).hexdigest()[:24]

    vdir = OUT / variant
    ckpt_dir = vdir / "checkpoints"
    done_dir = vdir / "completed_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    marker = done_dir / f"fold_{fold_idx}_complete.json"

    if resume and marker.is_file():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if old.get("fold_fingerprint") == fold_fp:
            print(f"[SKIP] {variant} Fold {fold_idx} already complete (fp={fold_fp[:12]}).")
            return

    verify_frozen_artifacts()
    cpu_cfg = R.configure_safe_local_cpu(intra_threads=intra, inter_threads=inter, below_normal=True)
    import tensorflow as tf
    from tensorflow.keras import callbacks

    t0_fold = time.perf_counter()
    print(f"=== Running {variant} | Fold {fold_idx} | intra={intra} inter={inter} | Free RAM={psutil.virtual_memory().available/1e9:.2f} GB ===")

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

    aug_cfg = cfg["augmentation"]
    tr_cfg = cfg["training"]
    clip_val = float(cfg["preprocessing"]["clip_std"])

    # Exact same augmentation RNG & order as Phase 2B Strategy C2
    X_tr_aug, y_tr_aug = R.augment_set_inplace_alloc(X[in_tr_mask], y[in_tr_mask], aug_cfg, np.random.default_rng(seed + fold_idx))
    n_copies = int(aug_cfg["n_aug_per_window"])
    ov_tr_aug = np.tile(overlaps[in_tr_mask], 1 + n_copies).astype(np.float32)
    assert len(ov_tr_aug) == len(y_tr_aug)

    X_val, y_val = X[in_val_mask].copy(), y[in_val_mask]
    X_te, y_te = X[out_te_mask].copy(), y[out_te_mask]
    del X
    gc.collect()

    mu = X_tr_aug.mean(axis=(0, 1)).astype(np.float32)
    sd = X_tr_aug.std(axis=(0, 1)).astype(np.float32)
    sd = np.where(sd == 0.0, 1e-6, sd).astype(np.float32)

    X_tr_aug -= mu; X_tr_aug /= sd; np.clip(X_tr_aug, -clip_val, clip_val, out=X_tr_aug)
    X_val -= mu; X_val /= sd; np.clip(X_val, -clip_val, clip_val, out=X_val)
    X_te -= mu; X_te /= sd; np.clip(X_te, -clip_val, clip_val, out=X_te)

    # Build per-sample training weights strictly from inner_train
    n_pos, n_neg = max(int(y_tr_aug.sum()), 1), max(int((y_tr_aug == 0).sum()), 1)
    sw_tr = np.ones(len(y_tr_aug), dtype=np.float32)
    if vcfg["use_inv_freq"]:
        w0 = len(y_tr_aug) / (2.0 * n_neg)
        w1 = len(y_tr_aug) / (2.0 * n_pos)
        sw_tr[y_tr_aug == 0] = w0
        sw_tr[y_tr_aug == 1] = w1
    elif vcfg["pos_weight_fixed"] is not None:
        sw_tr[y_tr_aug == 0] = 1.0
        sw_tr[y_tr_aug == 1] = float(vcfg["pos_weight_fixed"])
    if vcfg["use_overlap_weight"]:
        sw_tr[y_tr_aug == 1] *= np.clip(ov_tr_aug[y_tr_aug == 1], 0.30, 1.00)

    tf.keras.backend.clear_session()
    det_info = R.set_all_seeds(fold_seed, enable_tf_det=bool(cfg["reproducibility"]["tf_op_determinism"]))
    model = build_cnn_with_loss(vcfg, lr=float(tr_cfg["learning_rate"]))
    ckpt_path = ckpt_dir / f"fold_{fold_idx}_best.weights.h5"
    res_cb = R.make_resource_callback(f"{variant}-F{fold_idx}")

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
    del X_tr_aug, y_tr_aug, sw_tr, ov_tr_aug
    gc.collect()

    if res_cb.aborted_low_ram:
        raise MemoryError(f"Aborted {variant} Fold {fold_idx} due to critically low RAM.")

    val_losses = [float(v) for v in hist.history["val_loss"]]
    best_epoch = int(np.argmin(val_losses) + 1)
    val_prob = model.predict(X_val, batch_size=256, verbose=0).ravel().astype(np.float64)
    te_prob = model.predict(X_te, batch_size=256, verbose=0).ravel().astype(np.float64)

    val_df = mc.loc[in_val_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    te_df = mc.loc[out_te_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    val_trials = trials_df[trials_df["subject_id"].isin(fmeta["inner_val_subjects"])].copy()
    te_trials = trials_df[trials_df["subject_id"].isin(fmeta["outer_test_subjects"])].copy()

    # Select thresholds strictly on inner_val
    sel_thrs, _ = R.select_val_thresholds(y_val, val_prob)
    ev100_thr, ev100_met = select_ev100_thr(val_df, val_trials, val_prob)
    sel_thrs["val_ev100"] = ev100_thr

    inner_metrics = {k: eval_full(val_df, val_trials, val_prob, v) for k, v in sel_thrs.items()}
    outer_metrics = {k: eval_full(te_df, te_trials, te_prob, v) for k, v in sel_thrs.items()}

    u14_eval = None
    if fmeta["u14_role"] == "outer_test":
        m14 = te_df["subject_id"] == 14
        u14_eval = {k: eval_full(te_df[m14], te_trials[te_trials["subject_id"] == 14], te_prob[m14.to_numpy()], v) for k, v in sel_thrs.items()}

    # Save OOF predictions atomically
    oof_out = te_df.copy()
    oof_out["outer_fold"] = fold_idx
    oof_out["predicted_probability"] = te_prob
    for k, v in sel_thrs.items():
        oof_out[f"thr_{k}"] = v
        oof_out[f"pred_{k}"] = (te_prob >= v).astype(int)
    oof_tmp = done_dir / f"fold_{fold_idx}_oof.csv.tmp"
    oof_out.to_csv(oof_tmp, index=False)
    oof_tmp.replace(done_dir / f"fold_{fold_idx}_oof.csv")

    meta = {
        "variant": variant, "vcfg": vcfg, "fold_fingerprint": fold_fp, "fold": fold_idx, "fold_seed": fold_seed,
        "cpu_config": cpu_cfg, "determinism": det_info,
        "outer_test_subjects": fmeta["outer_test_subjects"], "inner_val_subjects": fmeta["inner_val_subjects"],
        "u14_role": fmeta["u14_role"], "best_epoch": best_epoch, "epochs_run": len(val_losses),
        "best_inner_val_loss": float(np.min(val_losses)), "train_time_sec": train_sec,
        "total_fold_time_sec": round(time.perf_counter() - t0_fold, 2),
        "peak_rss_mb": round(res_cb.peak_rss_mb, 1), "min_system_free_ram_gb": round(res_cb.min_free_ram_gb, 2),
        "sys_cpu_pct_mean": round(float(np.mean(res_cb.sys_cpu_pcts)), 1) if res_cb.sys_cpu_pcts else None,
        "model_params": 29185, "selected_thresholds": sel_thrs, "val_ev100_constraint_met": ev100_met,
        "inner_val_metrics": inner_metrics, "outer_test_metrics": outer_metrics, "u14_outer_test_eval": u14_eval,
    }
    m_tmp = done_dir / f"fold_{fold_idx}_complete.json.tmp"
    m_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    m_tmp.replace(marker)

    m1, me = outer_metrics["val_f1_max"], outer_metrics["val_ev100"]
    print(
        f"[{variant} F{fold_idx}] DONE {meta['total_fold_time_sec']:.1f}s (ep={best_epoch}/{len(val_losses)}, "
        f"RSS={meta['peak_rss_mb']:.0f}MB, minRAM={meta['min_system_free_ram_gb']:.2f}GB) | "
        f"f1(t={sel_thrs['val_f1_max']:.2f}): F1={m1['f1']:.4f} PR={m1['pr_auc']:.4f} Ev={m1['events_detected']}/{m1['events_total']} EpFA/h={m1['pure_adl_ep_per_hr']:.1f} | "
        f"ev100(t={ev100_thr:.3f}): Ev={me['events_detected']}/{me['events_total']} EpFA/h={me['pure_adl_ep_per_hr']:.1f}"
    )


def aggregate_all():
    n_frozen = verify_frozen_artifacts()
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    trials_df = pd.read_pickle(EA_CACHE / "trials_c2.pkl")
    p3_params = json.loads((ROOT / "fall_detection_experiments/experiments/phase3/exp_p3_selected_parameters.json").read_text())

    rows = []
    sel_params = {}

    # Include frozen L0_baseline (Strategy C2) directly from Phase 2B OOFs
    l0_oofs = []
    sel_params["L0_baseline"] = {}
    for k in range(1, 6):
        fj = json.loads((EXP2B_C2 / "completed_folds" / f"fold_{k}_complete.json").read_text())
        df = pd.read_csv(EXP2B_C2 / "completed_folds" / f"fold_{k}_oof.csv")
        te_tr = trials_df[trials_df["subject_id"].isin(fj["outer_test_subjects"])].copy()
        ev100_t = float(p3_params["selected_parameters"]["A1_uncal_event_tuned_single__single__ev100"][f"fold_{k}"]["params"]["thr"])
        thrs = {"val_f1_max": float(fj["selected_thresholds"]["val_f1_max"]), "val_f2_max": float(fj["selected_thresholds"]["val_f2_max"]), "val_ev100": ev100_t}
        sel_params["L0_baseline"][f"fold_{k}"] = {"thresholds": thrs, "fold_fingerprint": fj["fold_fingerprint"]}
        for op, tv in thrs.items():
            m = eval_full(df, te_tr, df["predicted_probability"].to_numpy(), tv)
            rows.append({"variant": "L0_baseline", "op": op, "fold": k, "best_epoch": fj["best_epoch"], "train_sec": fj["train_time_sec"], **m})
        df["pred_val_f1_max"] = (df["predicted_probability"] >= thrs["val_f1_max"]).astype(int)
        df["pred_val_f2_max"] = (df["predicted_probability"] >= thrs["val_f2_max"]).astype(int)
        df["pred_val_ev100"] = (df["predicted_probability"] >= thrs["val_ev100"]).astype(int)
        l0_oofs.append(df)

    # Pooled L0
    cat0 = pd.concat(l0_oofs, ignore_index=True)
    for op in ("val_f1_max", "val_f2_max", "val_ev100"):
        # For pooled thresholded metrics, evaluate using per-fold binary predictions already computed
        m_p = eval_pooled_from_preds(cat0, trials_df, f"pred_{op}")
        rows.append({"variant": "L0_baseline", "op": op, "fold": "POOLED", "best_epoch": np.nan, "train_sec": np.nan, **m_p})

    # Include all completed variants
    for vname in VARIANTS:
        done_dir = OUT / vname / "completed_folds"
        if not all((done_dir / f"fold_{k}_complete.json").is_file() for k in range(1, 6)):
            continue
        sel_params[vname] = {}
        oofs = []
        for k in range(1, 6):
            fj = json.loads((done_dir / f"fold_{k}_complete.json").read_text())
            sel_params[vname][f"fold_{k}"] = {
                "thresholds": fj["selected_thresholds"],
                "val_ev100_constraint_met": fj["val_ev100_constraint_met"],
                "fold_fingerprint": fj["fold_fingerprint"],
                "best_epoch": fj["best_epoch"],
            }
            for op in ("val_f1_max", "val_f2_max", "val_ev100"):
                rows.append({"variant": vname, "op": op, "fold": k, "best_epoch": fj["best_epoch"], "train_sec": fj["train_time_sec"], **fj["outer_test_metrics"][op]})
            oofs.append(pd.read_csv(done_dir / f"fold_{k}_oof.csv"))
        cat = pd.concat(oofs, ignore_index=True)
        for op in ("val_f1_max", "val_f2_max", "val_ev100"):
            m_p = eval_pooled_from_preds(cat, trials_df, f"pred_{op}")
            rows.append({"variant": vname, "op": op, "fold": "POOLED", "best_epoch": np.nan, "train_sec": np.nan, **m_p})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "exp_p3_03_fold_metrics.csv", index=False)
    (OUT / "exp_p3_03_selected_parameters.json").write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_artifacts_verified": n_frozen,
        "variants": VARIANTS,
        "selected_parameters": sel_params,
    }, indent=2), encoding="utf-8")

    p_df = res_df[res_df["fold"] == "POOLED"][
        ["variant", "op", "events_detected", "events_missed", "event_recall", "recall", "precision", "f1", "f2",
         "pr_auc", "pure_adl_ep_per_hr", "pure_adl_fa_sec_per_hr", "latency_median_sec", "brier", "ece"]
    ]
    print("\n=== EXP-P3-03 POOLED OUTER-TEST COMPARISON ===")
    print(p_df.to_string(index=False))


def eval_pooled_from_preds(df: pd.DataFrame, trials_df: pd.DataFrame, pred_col: str) -> dict:
    y = df["true_label"].to_numpy(dtype=np.int32)
    prob = df["predicted_probability"].to_numpy(dtype=np.float64)
    pred = df[pred_col].to_numpy(dtype=np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)
    d = df[["trial_id", "is_fall_folder", "window_t0", "window_t1", "true_label", pred_col]].sort_values(["trial_id", "window_t0"])
    tr_map = trials_df.set_index("trial_id")
    adl_hr = float(trials_df.loc[~trials_df["is_fall_folder"], "duration_sec"].sum()) / 3600.0
    adl_ep, adl_fp_win, adl_fa_dur_sec, bnd_fp_win, ev_tot, ev_det, lats = 0, 0, 0.0, 0, 0, 0, []
    for tid, g in d.groupby("trial_id", sort=False):
        tr = tr_map.loc[tid]
        pr_arr, y_arr = g[pred_col].to_numpy(dtype=np.int32), g["true_label"].to_numpy(dtype=np.int32)
        if not bool(tr["is_fall_folder"]):
            adl_fp_win += int(pr_arr.sum())
            if pr_arr.any():
                diff = np.diff(np.concatenate(([0], pr_arr, [0])))
                starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
                adl_ep += len(starts)
                t0s, t1s = g["window_t0"].to_numpy(), g["window_t1"].to_numpy()
                for s, e in zip(starts, ends):
                    adl_fa_dur_sec += float(t1s[e - 1] - t0s[s])
        else:
            bnd_fp_win += int(((y_arr == 0) & (pr_arr == 1)).sum())
            if bool(tr["has_annotated_fall_event"]):
                ev_tot += 1
                hits = np.where((y_arr == 1) & (pr_arr == 1))[0]
                if len(hits) > 0:
                    ev_det += 1
                    lats.append(float(g["window_t1"].iloc[hits[0]] - float(tr["fall_start"])))
    return {
        "threshold": float("nan"), "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "recall": float(rec), "precision": float(prec), "f1": float(f1), "f2": float(f2),
        "pr_auc": float(average_precision_score(y, prob)), "roc_auc": float(roc_auc_score(y, prob)),
        "events_total": int(ev_tot), "events_detected": int(ev_det), "events_missed": int(ev_tot - ev_det),
        "event_recall": float(ev_det / max(ev_tot, 1)),
        "pure_adl_fp_win": int(adl_fp_win), "fall_bnd_fp_win": int(bnd_fp_win), "pure_adl_episodes": int(adl_ep),
        "pure_adl_ep_per_hr": float(adl_ep / adl_hr), "pure_adl_fa_sec_per_hr": float(adl_fa_dur_sec / adl_hr),
        "latency_median_sec": float(np.median(lats)) if lats else float("nan"),
        "brier": float(brier_score_loss(y, prob)), "ece": compute_ece(y, prob, 10),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "aggregate"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS.keys()))
    ap.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--intra-threads", type=int, default=6)
    ap.add_argument("--inter-threads", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "run":
        assert args.variant and args.fold
        run_single_fold(args.variant, args.fold, args.intra_threads, args.inter_threads, resume=not args.no_resume)
    else:
        aggregate_all()


if __name__ == "__main__":
    main()
