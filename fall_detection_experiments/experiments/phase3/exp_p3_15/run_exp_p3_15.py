"""EXP-P3-15 — ESP32-S3 Deployment Feasibility Audit (Desktop INT8 Verification + Blocker Audit)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06"))
import run_exp_p3_06 as P306  # noqa: E402

OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_15"
OUT.mkdir(parents=True, exist_ok=True)
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
P2B_F1 = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2" / "completed_folds" / "fold_1_complete.json"


def verify_frozen():
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mm = sum(1 for rel, exp in manifest.items() if not (ROOT / rel).exists() or hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != exp)
    assert mm == 0, f"Frozen manifest mismatch: {mm}"
    print(f"[OK] 63/63 frozen WEDA hashes verified (0 mismatches).")


def run_int8_desktop(tflite_path: Path, X_f32: np.ndarray) -> np.ndarray:
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    preds = np.empty(len(X_f32), dtype=np.float32)
    for i in range(len(X_f32)):
        xq = np.clip(np.round(X_f32[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], xq)
        interp.invoke()
        yq = interp.get_tensor(out["index"]).astype(np.float32)
        preds[i] = (yq.ravel()[0] - out_zp) * out_scale
    return preds


def main():
    verify_frozen()

    models = {
        "L0_fold1": {
            "tflite": ROOT / "fall_detection_experiments/experiments/phase3/exp_p3_06/checkpoints/fold_1_int8.tflite",
            "weights": ROOT / "fall_detection_experiments/experiments/phase3/exp_p3_06/checkpoints/fold_1_best.weights.h5",
            "thr": 0.900,
        },
        "L2_fold1": {
            "tflite": ROOT / "fall_detection_experiments/experiments/phase3/exp_p3_13b/L2/checkpoints/fold_1_int8.tflite",
            "weights": ROOT / "fall_detection_experiments/experiments/phase3/exp_p3_13b/L2/checkpoints/fold_1_best.weights.h5",
            "thr": 0.950,
        },
    }

    # Load 50 representative Fold 1 outer_test windows (25 fall + 25 ADL)
    X = np.load(EA_CACHE / "X_c2.npy")
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    f1_norm = json.loads(P2B_F1.read_text(encoding="utf-8"))["normalization"]
    mu = np.array(f1_norm["mean"], dtype=np.float32).reshape(1, 1, 8)
    sd = np.array(f1_norm["std"], dtype=np.float32).reshape(1, 1, 8)
    f1_te = mc[mc["outer_fold"] == 1]
    fall_idx = f1_te[f1_te["true_label"] == 1]["window_index"].values[:25]
    adl_idx = f1_te[f1_te["true_label"] == 0]["window_index"].values[:25]
    sel_idx = np.concatenate([fall_idx, adl_idx])
    X_test = np.clip((X[sel_idx] - mu) / sd, -6.0, 6.0).astype(np.float32)

    comp_rows, mem_rows, par_rows, lat_rows = [], [], [], []
    for name, cfg in models.items():
        fp = cfg["tflite"]
        raw_b = fp.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        interp = tf.lite.Interpreter(model_path=str(fp))
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        ops = sorted({d["op_name"] for d in interp._get_ops_details()})
        # Sum of intermediate activation tensor bytes (upper-bound proxy; actual TFLM arena requires hardware)
        td = interp.get_tensor_details()
        act_bytes = sum(int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize for t in td if len(t["shape"]) > 0 and t["dtype"] == np.int8)

        # Desktop Float32 vs Desktop INT8 parity (NOT ESP32-S3 hardware!)
        m = P306.build_inception_cnn()
        m.load_weights(cfg["weights"])
        p_f32 = m.predict(X_test, batch_size=50, verbose=0).ravel()
        p_i8 = run_int8_desktop(fp, X_test)
        abs_err = np.abs(p_f32 - p_i8)
        disagree = int(np.sum((p_f32 >= cfg["thr"]) != (p_i8 >= cfg["thr"])))

        comp_rows.append({
            "model": name, "params": 24929, "tflite_bytes": len(raw_b), "tflite_kb": round(len(raw_b) / 1024.0, 2),
            "sha256": sha, "input_shape": str(inp["shape"].tolist()), "input_dtype": inp["dtype"].__name__,
            "input_scale": round(float(inp["quantization"][0]), 6), "input_zp": int(inp["quantization"][1]),
            "output_shape": str(out["shape"].tolist()), "output_dtype": out["dtype"].__name__,
            "output_scale": round(float(out["quantization"][0]), 6), "output_zp": int(out["quantization"][1]),
            "n_ops": len(ops), "ops": ";".join(ops), "esp32_hardware_status": "BLOCKED_NO_FIRMWARE_SOURCE_OR_DEVICE",
        })
        mem_rows.append({
            "model": name, "flash_model_kb": round(len(raw_b) / 1024.0, 2),
            "desktop_int8_tensor_sum_kb": round(act_bytes / 1024.0, 2),
            "esp32_flash_total_kb": "UNAVAILABLE_NO_FIRMWARE_SOURCE",
            "esp32_peak_arena_kb": "UNAVAILABLE_NO_HARDWARE",
        })
        lat_rows.append({
            "model": name, "esp32_mean_ms": "UNAVAILABLE_NO_HARDWARE", "esp32_median_ms": "UNAVAILABLE_NO_HARDWARE",
            "esp32_p95_ms": "UNAVAILABLE_NO_HARDWARE", "esp32_max_ms": "UNAVAILABLE_NO_HARDWARE",
            "esp32_watchdog_events": "UNAVAILABLE_NO_HARDWARE",
        })
        par_rows.append({
            "model": name, "comparison": "desktop_f32_vs_desktop_int8_NOT_ESP32", "n_windows": len(X_test),
            "threshold": cfg["thr"], "mae": round(float(abs_err.mean()), 5),
            "max_abs_err": round(float(abs_err.max()), 5), "class_disagreements": disagree,
            "esp32_vs_desktop_int8_mae": "UNAVAILABLE_NO_HARDWARE",
        })
        print(f"[OK] {name}: {len(raw_b)/1024:.2f} KB | ops={len(ops)} | desktop F32-vs-INT8 MAE={abs_err.mean():.5f}, MaxErr={abs_err.max():.5f}, Disagree={disagree}/{len(X_test)}")

    pd.DataFrame(comp_rows).to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(mem_rows).to_csv(OUT / "memory_results.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(OUT / "latency_results.csv", index=False)
    pd.DataFrame(par_rows).to_csv(OUT / "numerical_parity.csv", index=False)
    verify_frozen()


if __name__ == "__main__":
    main()
