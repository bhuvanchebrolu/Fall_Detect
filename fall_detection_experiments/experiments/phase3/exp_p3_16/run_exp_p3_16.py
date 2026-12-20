"""EXP-P3-16 — Stratified INT8 Re-Quantization & Full Outer-Test Parity Audit (5 L0 + 5 L2)."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from sklearn.metrics import average_precision_score

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"))
import run_exp_p3_06 as P306  # noqa: E402

EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
SHARED_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "shared_subject_folds.json"
P2B_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2" / "completed_folds"
P06_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"
P13B_L2 = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_13b" / "L2"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_16"
(OUT / "L0").mkdir(parents=True, exist_ok=True)
(OUT / "L2").mkdir(parents=True, exist_ok=True)


def set_safe_cpu():
    try:
        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def verify_frozen(label: str):
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mm = sum(1 for rel, exp in manifest.items() if not (ROOT / rel).exists() or hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != exp)
    assert mm == 0, f"Frozen manifest ({label}) mismatch: {mm}"
    print(f"[OK] {label}: 63/63 frozen WEDA hashes verified (0 mismatches).")


def build_stratified_cal_indices(mc_tr: pd.DataFrame, n_fall: int = 250, n_adl: int = 250, seed: int = 42) -> np.ndarray:
    """Select n_fall + n_adl natural unaugmented inner_train windows stratified by activity and peak_A."""
    rng = np.random.default_rng(seed)

    def sample_strat(df: pd.DataFrame, target_n: int) -> np.ndarray:
        acts = sorted(df["activity"].unique())
        per_act = max(1, target_n // len(acts))
        picked = []
        for a in acts:
            sub = df[df["activity"] == a].sort_values("peak_A")
            k = min(per_act, len(sub))
            # Evenly spaced across peak_A quantiles so low & high energy are both covered
            pos = np.linspace(0, len(sub) - 1, k, dtype=int)
            picked.extend(sub.index.values[pos].tolist())
        picked = list(dict.fromkeys(picked))
        if len(picked) < target_n:
            rem = df.index.difference(picked).values
            extra = rng.choice(rem, size=min(target_n - len(picked), len(rem)), replace=False)
            picked.extend(extra.tolist())
        return np.array(picked[:target_n], dtype=np.int64)

    f_idx = sample_strat(mc_tr[mc_tr["true_label"] == 1], n_fall)
    a_idx = sample_strat(mc_tr[mc_tr["true_label"] == 0], n_adl)
    cal = np.concatenate([f_idx, a_idx])
    rng.shuffle(cal)
    return cal


def export_int8_stratified(model, X_cal: np.ndarray, out_path: Path) -> float:
    def rep_gen():
        for i in range(len(X_cal)):
            yield [X_cal[i : i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl_bytes = conv.convert()
    out_path.write_bytes(tfl_bytes)
    return round(len(tfl_bytes) / 1024.0, 2)


def run_int8_batch(tflite_path: Path, X_f32: np.ndarray) -> np.ndarray:
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_s, in_zp = inp["quantization"]
    out_s, out_zp = out["quantization"]
    preds = np.empty(len(X_f32), dtype=np.float32)
    for i in range(len(X_f32)):
        xq = np.clip(np.round(X_f32[i : i + 1] / in_s + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], xq)
        interp.invoke()
        yq = interp.get_tensor(out["index"]).astype(np.float32)
        preds[i] = (yq.ravel()[0] - out_zp) * out_s
    return preds


def main():
    t0 = time.time()
    set_safe_cpu()
    verify_frozen("BEFORE")

    X = np.load(EA_CACHE / "X_c2.npy")
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    folds = json.loads(SHARED_FOLDS.read_text(encoding="utf-8"))
    folds = folds.get("folds", folds)
    l0_sel = json.loads((P06_DIR / "selected_parameters.json").read_text(encoding="utf-8"))["selected_parameters"]

    cal_rows, art_rows, pf_rows = [], [], []
    pooled_store = {arm: {"y": [], "f32": [], "i8": [], "p_f32": [], "p_i8": [], "tid": [], "is_fall_folder": []} for arm in ["L0", "L2"]}

    for fidx in range(1, 6):
        fk = f"fold_{fidx}"
        fmeta = folds[str(fidx)]
        in_tr = mc["subject_id"].isin(fmeta["inner_train_subjects"]).values
        out_te = mc["subject_id"].isin(fmeta["outer_test_subjects"]).values

        # Audit old [:200] prefix bug
        old_prefix_falls = int(mc.loc[in_tr, "true_label"].iloc[:200].sum())

        # Stratified inner_train-only calibration set (500 natural windows)
        mc_tr = mc[in_tr]
        cal_idx = build_stratified_cal_indices(mc_tr, n_fall=250, n_adl=250, seed=100 + fidx)
        cal_df = mc.loc[cal_idx]
        cal_rows.append({
            "fold": fidx, "old_prefix200_falls": old_prefix_falls, "old_prefix200_adls": 200 - old_prefix_falls,
            "new_cal_total": len(cal_idx), "new_cal_falls": int((cal_df["true_label"] == 1).sum()),
            "new_cal_adls": int((cal_df["true_label"] == 0).sum()),
            "n_fall_types_covered": int(cal_df.loc[cal_df["true_label"] == 1, "activity"].nunique()),
            "n_adl_types_covered": int(cal_df.loc[cal_df["true_label"] == 0, "activity"].nunique()),
            "peak_A_min": round(float(cal_df["peak_A"].min()), 2), "peak_A_median": round(float(cal_df["peak_A"].median()), 2),
            "peak_A_max": round(float(cal_df["peak_A"].max()), 2),
        })

        f_norm = json.loads((P2B_FOLDS / f"{fk}_complete.json").read_text(encoding="utf-8"))["normalization"]
        mu = np.array(f_norm["mean"], dtype=np.float32).reshape(1, 1, 8)
        sd = np.array(f_norm["std"], dtype=np.float32).reshape(1, 1, 8)
        clip_v = float(f_norm["clip"])

        X_cal = np.clip((X[cal_idx] - mu) / sd, -clip_v, clip_v).astype(np.float32)
        X_te = np.clip((X[out_te] - mu) / sd, -clip_v, clip_v).astype(np.float32)
        mc_te = mc[out_te]

        l2_meta = json.loads((P13B_L2 / "completed_folds" / f"{fk}_complete.json").read_text(encoding="utf-8"))
        arms_cfg = {
            "L0": {"weights": P06_DIR / "checkpoints" / f"{fk}_best.weights.h5", "thr": float(l0_sel[fk]["thresholds"]["val_ev100"])},
            "L2": {"weights": P13B_L2 / "checkpoints" / f"{fk}_best.weights.h5", "thr": float(l2_meta["selected_thresholds"]["val_ev100"])},
        }

        for arm, cfg in arms_cfg.items():
            tf.keras.backend.clear_session()
            m = P306.build_inception_cnn()
            m.load_weights(cfg["weights"])
            tfl_out = OUT / arm / f"{fk}_int8.tflite"
            kb = export_int8_stratified(m, X_cal, tfl_out)

            p_f32 = m.predict(X_te, batch_size=256, verbose=0).ravel().astype(np.float32)
            p_i8 = run_int8_batch(tfl_out, X_te)
            assert np.all(np.isfinite(p_f32)) and np.all(np.isfinite(p_i8))

            thr = cfg["thr"]
            pred_f32 = (p_f32 >= thr).astype(int)
            pred_i8 = (p_i8 >= thr).astype(int)
            err = np.abs(p_f32 - p_i8)
            dis = int(np.sum(pred_f32 != pred_i8))

            interp = tf.lite.Interpreter(model_path=str(tfl_out))
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            out = interp.get_output_details()[0]
            ops = sorted({d["op_name"] for d in interp._get_ops_details()})
            raw_b = tfl_out.read_bytes()
            art_rows.append({
                "arm": arm, "fold": fidx, "bytes": len(raw_b), "kb": kb,
                "sha256": hashlib.sha256(raw_b).hexdigest(),
                "in_shape": str(inp["shape"].tolist()), "in_dtype": inp["dtype"].__name__,
                "in_scale": round(float(inp["quantization"][0]), 6), "in_zp": int(inp["quantization"][1]),
                "out_shape": str(out["shape"].tolist()), "out_dtype": out["dtype"].__name__,
                "out_scale": round(float(out["quantization"][0]), 6), "out_zp": int(out["quantization"][1]),
                "n_ops": len(ops),
            })

            pf_rows.append({
                "arm": arm, "fold": fidx, "n_windows": len(X_te), "thr_ev100": thr,
                "mae": round(float(err.mean()), 5), "max_abs_err": round(float(err.max()), 5),
                "disagreements": dis, "disagreement_pct": round(100.0 * dis / len(X_te), 4),
                "pr_auc_f32": round(float(average_precision_score(mc_te["true_label"].values, p_f32)), 4),
                "pr_auc_int8": round(float(average_precision_score(mc_te["true_label"].values, p_i8)), 4),
            })

            st = pooled_store[arm]
            st["y"].append(mc_te["true_label"].values)
            st["f32"].append(p_f32)
            st["i8"].append(p_i8)
            st["p_f32"].append(pred_f32)
            st["p_i8"].append(pred_i8)
            st["tid"].append(mc_te["trial_id"].values)
            st["is_fall_folder"].append(mc_te["is_fall_folder"].values)
            print(f"[OK] {arm} F{fidx} ({kb} KB) | MAE={err.mean():.5f} MaxErr={err.max():.5f} Dis={dis}/{len(X_te)} ({100*dis/len(X_te):.2f}%)")
            del m
            gc.collect()

    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_distribution.csv", index=False)
    pd.DataFrame(art_rows).to_csv(OUT / "model_artifact_audit.csv", index=False)
    pd.DataFrame(pf_rows).to_csv(OUT / "per_fold_parity.csv", index=False)

    pooled_rows, ev_rows = [], []
    for arm in ["L0", "L2"]:
        st = pooled_store[arm]
        y = np.concatenate(st["y"])
        f32 = np.concatenate(st["f32"])
        i8 = np.concatenate(st["i8"])
        pf32 = np.concatenate(st["p_f32"])
        pi8 = np.concatenate(st["p_i8"])
        tid = np.concatenate(st["tid"])
        iff = np.concatenate(st["is_fall_folder"])
        err = np.abs(f32 - i8)
        dis = int(np.sum(pf32 != pi8))
        pooled_rows.append({
            "arm": arm, "n_windows": len(y), "mae": round(float(err.mean()), 5), "max_abs_err": round(float(err.max()), 5),
            "disagreements": dis, "disagreement_pct": round(100.0 * dis / len(y), 4),
            "pr_auc_f32": round(float(average_precision_score(y, f32)), 4),
            "pr_auc_int8": round(float(average_precision_score(y, i8)), 4),
        })
        df_ev = pd.DataFrame({"tid": tid, "y": y, "pf32": pf32, "pi8": pi8, "iff": iff})
        df_f = df_ev[df_ev["y"] == 1].groupby("tid").agg(d32=("pf32", "max"), d8=("pi8", "max"))
        adl_fp32 = int(df_ev.loc[~df_ev["iff"], "pf32"].sum())
        adl_fp8 = int(df_ev.loc[~df_ev["iff"], "pi8"].sum())
        ev_rows.append({
            "arm": arm, "events_total": len(df_f),
            "events_det_f32": int(df_f["d32"].sum()), "event_recall_f32": round(float(df_f["d32"].mean()), 4),
            "events_det_int8": int(df_f["d8"].sum()), "event_recall_int8": round(float(df_f["d8"].mean()), 4),
            "event_diff_int8_minus_f32": int(df_f["d8"].sum() - df_f["d32"].sum()),
            "pure_adl_fp_win_f32": adl_fp32, "pure_adl_fp_win_int8": adl_fp8,
        })

    pd.DataFrame(pooled_rows).to_csv(OUT / "pooled_parity.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(OUT / "event_level_parity.csv", index=False)
    verify_frozen("AFTER")
    print("\n=== POOLED PARITY (15,772 OUTER-TEST WINDOWS) ===")
    print(pd.DataFrame(pooled_rows).to_string(index=False))
    print("\n=== EVENT-LEVEL PARITY (350 FALL EVENTS) ===")
    print(pd.DataFrame(ev_rows).to_string(index=False))
    print(f"\n[DONE] Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
