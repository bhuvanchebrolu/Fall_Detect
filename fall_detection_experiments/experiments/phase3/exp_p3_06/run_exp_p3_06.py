"""EXP-P3-06: Lightweight InceptionTime-inspired 1D CNN (<45k params, ESP32-S3 INT8 compatible).

Strictly preserves:
- Strategy C2 preprocessing (frozen _cache) & 5 frozen subject-level folds
- L1 overlap-weighted BCE loss, exact augmentation RNG (inner_train only), normalization (inner_train only), seeds
- Safe CPU policy (intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS) + low-RAM abort
- Zero modification to existing CNN, L1 artifacts, Phase 2B, or firmware.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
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
import phase2b_runner as R  # noqa: E402
import run_exp_p3_03 as P303  # noqa: E402

SHARED_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "shared_subject_folds.json"
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
L1_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_03" / "L1_overlap_weighted_bce" / "completed_folds"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"
OUT.mkdir(parents=True, exist_ok=True)


def inception_module(x, bottleneck_filters: int = 16, branch_filters: int = 16, use_residual: bool = False):
    from tensorflow.keras import layers

    bn_in = layers.Conv1D(bottleneck_filters, 1, padding="same", use_bias=False)(x)
    b3 = layers.Conv1D(branch_filters, 3, padding="same", use_bias=False)(bn_in)
    b7 = layers.Conv1D(branch_filters, 7, padding="same", use_bias=False)(bn_in)
    b15 = layers.Conv1D(branch_filters, 15, padding="same", use_bias=False)(bn_in)
    bp = layers.MaxPooling1D(3, strides=1, padding="same")(x)
    bp = layers.Conv1D(branch_filters, 1, padding="same", use_bias=False)(bp)

    out = layers.Concatenate()([b3, b7, b15, bp])  # 4 * branch_filters = 64
    if use_residual:
        out = layers.Add()([out, x])
    out = layers.BatchNormalization()(out)
    out = layers.Activation("relu")(out)
    return out


def build_inception_cnn(lr: float = 1e-3):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(128, 8))
    x = inception_module(inp, bottleneck_filters=16, branch_filters=16, use_residual=False)  # (128, 64)
    x = layers.MaxPooling1D(2)(x)  # (64, 64)
    x = layers.Dropout(0.2)(x)

    x = inception_module(x, bottleneck_filters=16, branch_filters=16, use_residual=True)  # (64, 64)
    x = layers.MaxPooling1D(2)(x)  # (32, 64)
    x = layers.Dropout(0.3)(x)

    # Temporal-order-preserving 3-segment pooling (pre / mid / post), 100% TFLite INT8 native
    x = layers.AveragePooling1D(pool_size=10, strides=10, padding="valid")(x)  # (3, 64)
    x = layers.Flatten()(x)  # (192,)
    x = layers.Dense(48, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    m = models.Model(inp, out, name="inception_time_lite_1d")
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy", metrics=["accuracy"])
    assert m.count_params() < 45000, f"Param budget exceeded: {m.count_params()}"
    return m


def export_int8_tflite_size(model, X_rep: np.ndarray, out_path: Path) -> float:
    import tensorflow as tf

    def rep_gen():
        for i in range(min(200, len(X_rep))):
            yield [X_rep[i : i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl_bytes = conv.convert()
    out_path.write_bytes(tfl_bytes)
    return round(len(tfl_bytes) / 1024.0, 2)


def run_fold(fold_idx: int, intra: int, inter: int, resume: bool):
    cfg = json.loads((ROOT / "configs" / "strategy_c2.json").read_text(encoding="utf-8"))
    folds_meta = json.loads(SHARED_FOLDS.read_text(encoding="utf-8"))
    folds_meta = folds_meta.get("folds", folds_meta)
    fmeta = folds_meta[str(fold_idx)]

    seed = int(cfg["reproducibility"]["seed"])
    fold_seed = seed + 100 * fold_idx
    fp_payload = {"arch": "inception_time_lite_1d_3seg", "loss": "L1_overlap_weighted_bce", "c2_cfg": cfg, "fmeta": fmeta, "fold_seed": fold_seed}
    fold_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode()).hexdigest()[:24]

    ckpt_dir = OUT / "checkpoints"
    done_dir = OUT / "completed_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    marker = done_dir / f"fold_{fold_idx}_complete.json"

    if resume and marker.is_file():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if old.get("fold_fingerprint") == fold_fp:
            print(f"[SKIP] InceptionLite Fold {fold_idx} already complete (fp={fold_fp[:12]}).")
            return

    P303.verify_frozen_artifacts()
    cpu_cfg = R.configure_safe_local_cpu(intra_threads=intra, inter_threads=inter, below_normal=True)
    import tensorflow as tf
    from tensorflow.keras import callbacks

    t0_fold = time.perf_counter()
    print(f"=== Running InceptionLite (L1) | Fold {fold_idx} | intra={intra} inter={inter} | Free RAM={psutil.virtual_memory().available/1e9:.2f} GB ===")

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

    X_tr_aug, y_tr_aug = R.augment_set_inplace_alloc(X[in_tr_mask], y[in_tr_mask], aug_cfg, np.random.default_rng(seed + fold_idx))
    ov_tr_aug = np.tile(overlaps[in_tr_mask], 1 + int(aug_cfg["n_aug_per_window"])).astype(np.float32)
    X_val, y_val = X[in_val_mask].copy(), y[in_val_mask]
    X_te, y_te = X[out_te_mask].copy(), y[out_te_mask]
    del X
    gc.collect()

    mu = X_tr_aug.mean(axis=(0, 1)).astype(np.float32)
    sd = np.where(X_tr_aug.std(axis=(0, 1)) == 0.0, 1e-6, X_tr_aug.std(axis=(0, 1))).astype(np.float32)
    X_tr_aug -= mu; X_tr_aug /= sd; np.clip(X_tr_aug, -clip_val, clip_val, out=X_tr_aug)
    X_val -= mu; X_val /= sd; np.clip(X_val, -clip_val, clip_val, out=X_val)
    X_te -= mu; X_te /= sd; np.clip(X_te, -clip_val, clip_val, out=X_te)

    # Exact L1 overlap-weighted BCE sample weights (inner_train only)
    n_pos, n_neg = max(int(y_tr_aug.sum()), 1), max(int((y_tr_aug == 0).sum()), 1)
    sw_tr = np.ones(len(y_tr_aug), dtype=np.float32)
    sw_tr[y_tr_aug == 0] = len(y_tr_aug) / (2.0 * n_neg)
    sw_tr[y_tr_aug == 1] = (len(y_tr_aug) / (2.0 * n_pos)) * np.clip(ov_tr_aug[y_tr_aug == 1], 0.30, 1.00)

    tf.keras.backend.clear_session()
    det_info = R.set_all_seeds(fold_seed, enable_tf_det=bool(cfg["reproducibility"]["tf_op_determinism"]))
    model = build_inception_cnn(lr=float(tr_cfg["learning_rate"]))
    n_params = int(model.count_params())

    if fold_idx == 1:
        buf = io.StringIO()
        model.summary(print_fn=lambda s: buf.write(s + "\n"))
        (OUT / "model_summary.txt").write_text(buf.getvalue(), encoding="utf-8")

    ckpt_path = ckpt_dir / f"fold_{fold_idx}_best.weights.h5"
    res_cb = R.make_resource_callback(f"InceptionLite-F{fold_idx}")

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

    int8_kb = None
    if fold_idx == 1:
        int8_kb = export_int8_tflite_size(model, X_tr_aug[:200], ckpt_dir / "fold_1_int8.tflite")

    del X_tr_aug, y_tr_aug, sw_tr, ov_tr_aug
    gc.collect()
    if res_cb.aborted_low_ram:
        raise MemoryError(f"Aborted InceptionLite Fold {fold_idx} due to critically low RAM.")

    val_losses = [float(v) for v in hist.history["val_loss"]]
    best_epoch = int(np.argmin(val_losses) + 1)
    val_prob = model.predict(X_val, batch_size=256, verbose=0).ravel().astype(np.float64)

    t_inf0 = time.perf_counter()
    te_prob = model.predict(X_te, batch_size=256, verbose=0).ravel().astype(np.float64)
    inf_b256 = round(1000.0 * (time.perf_counter() - t_inf0) / max(len(X_te), 1), 4)
    _ = model(X_te[:1], training=False)
    t_s1 = time.perf_counter()
    for i in range(min(50, len(X_te))):
        _ = model(X_te[i : i + 1], training=False)
    inf_b1 = round(1000.0 * (time.perf_counter() - t_s1) / min(50, len(X_te)), 3)

    val_df = mc.loc[in_val_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    te_df = mc.loc[out_te_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    val_trials = trials_df[trials_df["subject_id"].isin(fmeta["inner_val_subjects"])].copy()
    te_trials = trials_df[trials_df["subject_id"].isin(fmeta["outer_test_subjects"])].copy()

    sel_thrs, _ = R.select_val_thresholds(y_val, val_prob)
    ev100_thr, ev100_met = P303.select_ev100_thr(val_df, val_trials, val_prob)
    sel_thrs["val_ev100"] = ev100_thr

    inner_metrics = {k: P303.eval_full(val_df, val_trials, val_prob, v) for k, v in sel_thrs.items()}
    outer_metrics = {k: P303.eval_full(te_df, te_trials, te_prob, v) for k, v in sel_thrs.items()}

    u14_eval = None
    if fmeta["u14_role"] == "outer_test":
        m14 = te_df["subject_id"] == 14
        u14_eval = {k: P303.eval_full(te_df[m14], te_trials[te_trials["subject_id"] == 14], te_prob[m14.to_numpy()], v) for k, v in sel_thrs.items()}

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
        "model": "inception_time_lite_1d", "loss": "L1_overlap_weighted_bce", "fold_fingerprint": fold_fp,
        "fold": fold_idx, "fold_seed": fold_seed, "cpu_config": cpu_cfg, "determinism": det_info,
        "outer_test_subjects": fmeta["outer_test_subjects"], "inner_val_subjects": fmeta["inner_val_subjects"],
        "u14_role": fmeta["u14_role"], "best_epoch": best_epoch, "epochs_run": len(val_losses),
        "best_inner_val_loss": float(np.min(val_losses)), "train_time_sec": train_sec,
        "total_fold_time_sec": round(time.perf_counter() - t0_fold, 2),
        "peak_rss_mb": round(res_cb.peak_rss_mb, 1), "min_system_free_ram_gb": round(res_cb.min_free_ram_gb, 2),
        "model_params": n_params, "model_float32_kb": round(n_params * 4 / 1024.0, 2), "int8_tflite_kb": int8_kb,
        "inference_ms_batch256": inf_b256, "inference_ms_batch1": inf_b1,
        "selected_thresholds": sel_thrs, "val_ev100_constraint_met": ev100_met,
        "inner_val_metrics": inner_metrics, "outer_test_metrics": outer_metrics, "u14_outer_test_eval": u14_eval,
    }
    m_tmp = done_dir / f"fold_{fold_idx}_complete.json.tmp"
    m_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    m_tmp.replace(marker)

    m1, me = outer_metrics["val_f1_max"], outer_metrics["val_ev100"]
    print(
        f"[InceptionLite F{fold_idx}] DONE {meta['total_fold_time_sec']:.1f}s (ep={best_epoch}/{len(val_losses)}, "
        f"params={n_params}, int8={int8_kb}KB, RSS={meta['peak_rss_mb']:.0f}MB) | "
        f"f1(t={sel_thrs['val_f1_max']:.2f}): F1={m1['f1']:.4f} PR={m1['pr_auc']:.4f} Ev={m1['events_detected']}/{m1['events_total']} EpFA/h={m1['pure_adl_ep_per_hr']:.1f} | "
        f"ev100(t={ev100_thr:.3f}): Ev={me['events_detected']}/{me['events_total']} EpFA/h={me['pure_adl_ep_per_hr']:.1f}"
    )


def aggregate():
    n_frozen = P303.verify_frozen_artifacts()
    trials_df = pd.read_pickle(EA_CACHE / "trials_c2.pkl")
    done_dir = OUT / "completed_folds"

    rows, sel_params, oofs_inc, oofs_l1 = [], {}, [], []
    for k in range(1, 6):
        fj = json.loads((done_dir / f"fold_{k}_complete.json").read_text())
        sel_params[f"fold_{k}"] = {
            "thresholds": fj["selected_thresholds"], "val_ev100_constraint_met": fj["val_ev100_constraint_met"],
            "fold_fingerprint": fj["fold_fingerprint"], "best_epoch": fj["best_epoch"],
            "model_params": fj["model_params"], "int8_tflite_kb": fj["int8_tflite_kb"],
            "inference_ms_batch1": fj["inference_ms_batch1"], "inference_ms_batch256": fj["inference_ms_batch256"],
        }
        for op in ("val_f1_max", "val_f2_max", "val_ev100"):
            rows.append({"model": "InceptionLite_L1", "op": op, "fold": k, "best_epoch": fj["best_epoch"], "train_sec": fj["train_time_sec"], **fj["outer_test_metrics"][op]})
        oofs_inc.append(pd.read_csv(done_dir / f"fold_{k}_oof.csv"))

        # Load frozen L1 benchmark for direct paired comparison
        fj1 = json.loads((L1_DIR / f"fold_{k}_complete.json").read_text())
        for op in ("val_f1_max", "val_f2_max", "val_ev100"):
            rows.append({"model": "BaselineCNN_L1", "op": op, "fold": k, "best_epoch": fj1["best_epoch"], "train_sec": fj1["train_time_sec"], **fj1["outer_test_metrics"][op]})
        oofs_l1.append(pd.read_csv(L1_DIR / f"fold_{k}_oof.csv"))

    cat_inc = pd.concat(oofs_inc, ignore_index=True)
    cat_l1 = pd.concat(oofs_l1, ignore_index=True)
    for mname, cat in [("BaselineCNN_L1", cat_l1), ("InceptionLite_L1", cat_inc)]:
        for op in ("val_f1_max", "val_f2_max", "val_ev100"):
            mp = P303.eval_pooled_from_preds(cat, trials_df, f"pred_{op}")
            rows.append({"model": mname, "op": op, "fold": "POOLED", "best_epoch": np.nan, "train_sec": np.nan, **mp})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "fold_metrics.csv", index=False)
    (OUT / "selected_parameters.json").write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_artifacts_verified": n_frozen,
        "selected_parameters": sel_params,
    }, indent=2), encoding="utf-8")

    print("\n=== POOLED COMPARISON: BaselineCNN_L1 vs InceptionLite_L1 ===")
    p_df = res_df[res_df["fold"] == "POOLED"][
        ["model", "op", "events_detected", "events_missed", "event_recall", "precision", "f1", "f2",
         "pr_auc", "pure_adl_ep_per_hr", "pure_adl_fa_sec_per_hr", "latency_median_sec", "ece"]
    ]
    print(p_df.to_string(index=False))

    print("\n=== TARGET ADL FALSE POSITIVES (D05, D08, D07, D09) at val_f1_max ===")
    for act in ("D05", "D08", "D07", "D09"):
        hr = float(trials_df.loc[trials_df["activity"] == act, "duration_sec"].sum()) / 3600.0
        out = []
        for nm, cat in [("CNN+L1", cat_l1), ("Inc+L1", cat_inc)]:
            sub = cat[cat["activity"] == act].sort_values(["trial_id", "window_t0"])
            fpw = int(sub["pred_val_f1_max"].sum())
            ep = sum(int((np.diff(np.concatenate(([0], g["pred_val_f1_max"].to_numpy(int), [0]))) == 1).sum()) for _, g in sub.groupby("trial_id"))
            out.append(f"{nm}={fpw}w ({ep/hr:.1f} ep/h)")
        print(f"  {act}: " + " | ".join(out))
    print(f"\n[done] frozen_verified={n_frozen}/63")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "aggregate"], required=True)
    ap.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--intra-threads", type=int, default=6)
    ap.add_argument("--inter-threads", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "run":
        assert args.fold
        run_fold(args.fold, args.intra_threads, args.inter_threads, resume=not args.no_resume)
    else:
        aggregate()


if __name__ == "__main__":
    main()
