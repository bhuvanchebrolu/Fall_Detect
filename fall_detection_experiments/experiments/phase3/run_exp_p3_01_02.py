"""Phase 3: EXP-P3-01 (Temporal Confirmation) + EXP-P3-02 (Temperature Calibration).

Strictly read-only with respect to Phase 2B checkpoints, OOFs, configs, baseline, and firmware.
- Generates inner_val probabilities via read-only inference using frozen Phase 2B Strategy C2 weights
  and verifies 100% bit-exact reproduction of stored inner_val confusion matrices.
- Fits Temperature Scaling (T) and selects all confirmation/threshold parameters STRICTLY on inner_val.
- Evaluates each frozen fold configuration ONCE on outer_test.
- Resets all temporal state at every recording (trial_id) boundary.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, confusion_matrix, log_loss

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "environment"))
import phase2b_runner as R  # noqa: E402

EXP2B = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2"
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3"
VIZ = OUT / "exp_p3_visualizations"
VIZ.mkdir(parents=True, exist_ok=True)

EPS = 1e-6
THR_GRID = np.round(np.arange(0.15, 0.96, 0.025), 4)
ALPHAS = [0.4, 0.5, 0.6, 0.7]
DELTAS = [0.10, 0.15, 0.20]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_temperature(y_val: np.ndarray, p_val: np.ndarray) -> float:
    z = prob_to_logit(p_val)
    y = np.asarray(y_val, dtype=np.float64)

    def nll(T: float) -> float:
        q = np.clip(sigmoid(z / T), EPS, 1.0 - EPS)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize_scalar(nll, bounds=(0.15, 8.0), method="bounded")
    return float(res.x)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def apply_temporal_rule_recording(probs: np.ndarray, method: str, params: dict) -> np.ndarray:
    """Strictly per-recording stateful alert sequence (0/1). State resets for every recording."""
    n = len(probs)
    out = np.zeros(n, dtype=np.int32)
    if method == "single":
        out[:] = (probs >= params["thr"]).astype(np.int32)
    elif method == "consec2":
        raw = (probs >= params["thr"]).astype(np.int32)
        for i in range(1, n):
            if raw[i] == 1 and raw[i - 1] == 1:
                out[i] = 1
    elif method == "k2of3":
        raw = (probs >= params["thr"]).astype(np.int32)
        for i in range(n):
            if raw[max(0, i - 2) : i + 1].sum() >= 2:
                out[i] = 1
    elif method == "ema":
        a, thr = params["alpha"], params["thr"]
        s = float(probs[0])
        out[0] = int(s >= thr)
        for i in range(1, n):
            s = a * float(probs[i]) + (1.0 - a) * s
            out[i] = int(s >= thr)
    elif method == "ema_hyst":
        a, ton, toff = params["alpha"], params["thr_on"], params["thr_off"]
        s = float(probs[0])
        state = int(s >= ton)
        out[0] = state
        for i in range(1, n):
            s = a * float(probs[i]) + (1.0 - a) * s
            if state == 0 and s >= ton:
                state = 1
            elif state == 1 and s < toff:
                state = 0
            out[i] = state
    else:
        raise ValueError(method)
    return out


def prep_grouped(df: pd.DataFrame, trials_df: pd.DataFrame):
    """Pre-index recording slices for ultra-fast evaluation on inner_val / outer_test."""
    df = df.sort_values(["trial_id", "window_t0"]).reset_index(drop=True)
    tr_map = trials_df.set_index("trial_id")
    recs = []
    for tid, g in df.groupby("trial_id", sort=False):
        idx = g.index.to_numpy()
        tr = tr_map.loc[tid]
        recs.append({
            "trial_id": tid,
            "subject_id": int(tr["subject_id"]),
            "activity": str(tr["activity"]),
            "is_fall_folder": bool(tr["is_fall_folder"]),
            "has_fall": bool(tr["has_annotated_fall_event"]),
            "fall_start": float(tr["fall_start"]) if pd.notna(tr["fall_start"]) else np.nan,
            "duration_sec": float(tr["duration_sec"]),
            "idx": idx,
            "y": g["true_label"].to_numpy(dtype=np.int32),
            "t0": g["window_t0"].to_numpy(dtype=np.float64),
            "t1": g["window_t1"].to_numpy(dtype=np.float64),
        })
    adl_dur_hr = sum(r["duration_sec"] for r in recs if not r["is_fall_folder"]) / 3600.0
    return df, recs, adl_dur_hr


def evaluate_predictions(y_all: np.ndarray, p_all: np.ndarray, pred_all: np.ndarray, recs: list[dict], adl_dur_hr: float):
    tn, fp, fn, tp = confusion_matrix(y_all, pred_all, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)

    adl_ep, adl_fp_win, adl_fa_dur_sec, bnd_fp_win = 0, 0, 0.0, 0
    ev_tot, ev_det, lats = 0, 0, []

    for r in recs:
        pr = pred_all[r["idx"]]
        y = r["y"]
        if not r["is_fall_folder"]:
            adl_fp_win += int(pr.sum())
            if pr.any():
                d = np.diff(np.concatenate(([0], pr, [0])))
                starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
                adl_ep += len(starts)
                for s, e in zip(starts, ends):
                    adl_fa_dur_sec += float(r["t1"][e - 1] - r["t0"][s])
        else:
            bnd_fp_win += int(((y == 0) & (pr == 1)).sum())
            if r["has_fall"]:
                ev_tot += 1
                hits = np.where((y == 1) & (pr == 1))[0]
                if len(hits) > 0:
                    ev_det += 1
                    lats.append(float(r["t1"][hits[0]] - r["fall_start"]))

    return {
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "recall": float(rec), "precision": float(prec), "f1": float(f1), "f2": float(f2),
        "events_total": int(ev_tot), "events_detected": int(ev_det), "events_missed": int(ev_tot - ev_det),
        "event_recall": float(ev_det / max(ev_tot, 1)),
        "pure_adl_fp_win": int(adl_fp_win), "fall_bnd_fp_win": int(bnd_fp_win),
        "pure_adl_episodes": int(adl_ep),
        "pure_adl_ep_per_hr": float(adl_ep / adl_dur_hr) if adl_dur_hr > 0 else np.nan,
        "pure_adl_fa_dur_sec": float(adl_fa_dur_sec),
        "pure_adl_fa_sec_per_hr": float(adl_fa_dur_sec / adl_dur_hr) if adl_dur_hr > 0 else np.nan,
        "latency_median_sec": float(np.median(lats)) if lats else np.nan,
        "latency_mean_sec": float(np.mean(lats)) if lats else np.nan,
        "brier": float(brier_score_loss(y_all, p_all)),
        "ece": compute_ece(y_all, p_all, 10),
        "nll": float(log_loss(y_all, np.clip(p_all, EPS, 1.0 - EPS), labels=[0, 1])),
    }


def predict_all_recs(p_all: np.ndarray, recs: list[dict], method: str, params: dict) -> np.ndarray:
    pred = np.zeros(len(p_all), dtype=np.int32)
    for r in recs:
        pred[r["idx"]] = apply_temporal_rule_recording(p_all[r["idx"]], method, params)
    return pred


def candidate_grid(method: str) -> list[dict]:
    if method in ("single", "consec2", "k2of3"):
        return [{"thr": float(t)} for t in THR_GRID]
    if method == "ema":
        return [{"alpha": a, "thr": float(t)} for a in ALPHAS for t in THR_GRID]
    if method == "ema_hyst":
        return [
            {"alpha": a, "thr_on": float(t), "thr_off": round(float(t - d), 4)}
            for a in ALPHAS for t in THR_GRID for d in DELTAS if t - d >= 0.05
        ]
    raise ValueError(method)


def tune_on_val(y_val, p_val, recs_val, adl_hr_val, method: str, target_ev_rec: float):
    cands = []
    for params in candidate_grid(method):
        pred = predict_all_recs(p_val, recs_val, method, params)
        m = evaluate_predictions(y_val, p_val, pred, recs_val, adl_hr_val)
        cands.append((params, m))
    feasible = [c for c in cands if c[1]["event_recall"] >= target_ev_rec - 1e-12]
    met_constraint = len(feasible) > 0
    pool = feasible if met_constraint else cands
    # Sort: if feasible -> minimize ep/hr, minimize fa_sec/hr, maximize f1, minimize latency; else maximize event_recall first
    if met_constraint:
        pool.sort(key=lambda c: (c[1]["pure_adl_ep_per_hr"], c[1]["pure_adl_fa_sec_per_hr"], -c[1]["f1"], c[1]["latency_median_sec"]))
    else:
        pool.sort(key=lambda c: (-c[1]["event_recall"], c[1]["pure_adl_ep_per_hr"], -c[1]["f1"]))
    best_params, best_val = pool[0]
    return best_params, best_val, met_constraint


def main():
    t_start = time.perf_counter()
    # 1. Record frozen SHA-256 hashes BEFORE
    frozen_before = json.loads((OUT / "error_analysis" / "frozen_artifact_hashes_before.json").read_text())
    for rel, h0 in frozen_before.items():
        assert sha256_file(ROOT / rel).lower() == h0.lower(), f"Frozen file changed before run: {rel}"
    print(f"[verify] {len(frozen_before)} frozen Phase 2B/baseline/config artifacts verified BEFORE run.")

    # 2. Load cached Strategy C2 dataset (exact frozen inputs)
    X_c2 = np.load(EA_CACHE / "X_c2.npy", mmap_mode="r")
    mc = pd.read_pickle(EA_CACHE / "master_c2.pkl")
    trials_c2 = pd.read_pickle(EA_CACHE / "trials_c2.pkl")
    folds_meta = json.loads((ROOT / "fall_detection_experiments/experiments/phase2b/shared_subject_folds.json").read_text())
    folds_meta = folds_meta.get("folds", folds_meta)

    # 3. Read-only inference on inner_val using frozen fold_{k}_best.weights.h5 + exact saved normalization
    R.configure_safe_local_cpu(intra_threads=6, inter_threads=1, below_normal=True)
    fold_data = {}
    val_verify_log = []
    for k in range(1, 6):
        fj = json.loads((EXP2B / "completed_folds" / f"fold_{k}_complete.json").read_text())
        val_subjs = set(fj["inner_val_subjects"])
        te_subjs = set(fj["outer_test_subjects"])
        assert val_subjs == set(folds_meta[str(k)]["inner_val_subjects"])
        assert te_subjs == set(folds_meta[str(k)]["outer_test_subjects"])
        assert val_subjs.isdisjoint(te_subjs)

        val_mask = mc["subject_id"].isin(val_subjs).to_numpy()
        X_val = np.array(X_c2[val_mask], dtype=np.float32)
        mu = np.array(fj["normalization"]["mean"], dtype=np.float32)
        sd = np.array(fj["normalization"]["std"], dtype=np.float32)
        clip = float(fj["normalization"]["clip"])
        X_val = np.clip((X_val - mu) / sd, -clip, clip)

        model = R.build_original_cnn(lr=1e-3)
        model.load_weights(str(EXP2B / "checkpoints" / f"fold_{k}_best.weights.h5"))
        p_val = model.predict(X_val, batch_size=256, verbose=0).ravel().astype(np.float64)
        del model, X_val

        val_df = mc.loc[val_mask, ["window_index", "trial_id", "subject_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
        val_df["predicted_probability"] = p_val
        val_df["outer_fold"] = k

        # Verify bit-exact reproduction of stored inner_val_metrics
        t1 = fj["selected_thresholds"]["val_f1_max"]
        tn, fp, fn, tp = confusion_matrix(val_df["true_label"], (p_val >= t1).astype(int), labels=[0, 1]).ravel()
        m_ref = fj["inner_val_metrics"]["val_f1_max"]
        assert (int(tp), int(tn), int(fp), int(fn)) == (m_ref["tp"], m_ref["tn"], m_ref["fp"], m_ref["fn"]), \
            f"Fold {k} inner_val mismatch: {(tp,tn,fp,fn)} vs {(m_ref['tp'],m_ref['tn'],m_ref['fp'],m_ref['fn'])}"
        val_verify_log.append({"fold": k, "val_windows": len(val_df), "val_f1_cm_exact_match": True, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})

        # Load frozen outer_test OOF
        te_df = pd.read_csv(EXP2B / "completed_folds" / f"fold_{k}_oof.csv")
        assert set(te_df["subject_id"].unique()) == te_subjs

        val_tr = trials_c2[trials_c2["subject_id"].isin(val_subjs)].copy()
        te_tr = trials_c2[trials_c2["subject_id"].isin(te_subjs)].copy()

        val_df_s, recs_val, adl_hr_val = prep_grouped(val_df, val_tr)
        te_df_s, recs_te, adl_hr_te = prep_grouped(te_df, te_tr)

        # Fit Temperature Scaling strictly on inner_val
        T_opt = fit_temperature(val_df_s["true_label"].to_numpy(), val_df_s["predicted_probability"].to_numpy())
        p_val_cal = sigmoid(prob_to_logit(val_df_s["predicted_probability"].to_numpy()) / T_opt)
        p_te_cal = sigmoid(prob_to_logit(te_df_s["predicted_probability"].to_numpy()) / T_opt)

        fold_data[k] = {
            "fj": fj, "T": T_opt,
            "val_df": val_df_s, "recs_val": recs_val, "adl_hr_val": adl_hr_val,
            "p_val_raw": val_df_s["predicted_probability"].to_numpy(dtype=np.float64),
            "p_val_cal": p_val_cal,
            "te_df": te_df_s, "recs_te": recs_te, "adl_hr_te": adl_hr_te,
            "p_te_raw": te_df_s["predicted_probability"].to_numpy(dtype=np.float64),
            "p_te_cal": p_te_cal,
        }
        print(f"[fold {k}] inner_val verified exact ({len(val_df_s)} win) | T={T_opt:.4f} | "
              f"outer_test Brier {brier_score_loss(te_df_s['true_label'], fold_data[k]['p_te_raw']):.5f}->{brier_score_loss(te_df_s['true_label'], p_te_cal):.5f} | "
              f"ECE {compute_ece(te_df_s['true_label'].to_numpy(), fold_data[k]['p_te_raw']):.4f}->{compute_ece(te_df_s['true_label'].to_numpy(), p_te_cal):.4f}")

    # 4. Run all ablations & methods across all 5 folds
    METHODS = ["single", "consec2", "k2of3", "ema", "ema_hyst"]
    TARGETS = [("ev98", 0.98), ("ev100", 1.00)]
    fold_rows = []
    selected_params = {}
    oof_store = {}  # (ablation, method, target) -> list of (te_df, p_te, pred_te)

    # 4a. Original Phase 2B baselines (val_f1_max and val_f2_max)
    for op_name, thr_key in [("orig_val_f1_max", "val_f1_max"), ("orig_val_f2_max", "val_f2_max")]:
        key = ("A0_baseline", op_name, "original")
        oof_store[key] = []
        for k in range(1, 6):
            fd = fold_data[k]
            thr = float(fd["fj"]["selected_thresholds"][thr_key])
            pred = predict_all_recs(fd["p_te_raw"], fd["recs_te"], "single", {"thr": thr})
            m = evaluate_predictions(fd["te_df"]["true_label"].to_numpy(), fd["p_te_raw"], pred, fd["recs_te"], fd["adl_hr_te"])
            fold_rows.append({"ablation": "A0_baseline", "method": op_name, "target": "original", "calibrated": False,
                              "fold": k, "T": 1.0, "val_constraint_met": True, "params": json.dumps({"thr": thr}), **m})
            oof_store[key].append((fd["te_df"], fd["p_te_raw"], pred))

    # 4b. A1 (Temporal only / Uncalibrated), A2 (Calibration only / single), A3 (Calibration + Temporal)
    for cal_flag in (False, True):
        for method in METHODS:
            ablation = ("A2_calibration_only" if method == "single" else "A3_cal_plus_temporal") if cal_flag else (
                "A1_uncal_event_tuned_single" if method == "single" else "A1_temporal_only"
            )
            for tname, tval in TARGETS:
                key = (ablation, method, tname)
                oof_store[key] = []
                selected_params[f"{ablation}__{method}__{tname}"] = {}
                for k in range(1, 6):
                    fd = fold_data[k]
                    p_val = fd["p_val_cal"] if cal_flag else fd["p_val_raw"]
                    p_te = fd["p_te_cal"] if cal_flag else fd["p_te_raw"]
                    y_val = fd["val_df"]["true_label"].to_numpy()
                    y_te = fd["te_df"]["true_label"].to_numpy()

                    best_p, best_vm, met = tune_on_val(y_val, p_val, fd["recs_val"], fd["adl_hr_val"], method, tval)
                    pred_te = predict_all_recs(p_te, fd["recs_te"], method, best_p)
                    m_te = evaluate_predictions(y_te, p_te, pred_te, fd["recs_te"], fd["adl_hr_te"])

                    selected_params[f"{ablation}__{method}__{tname}"][f"fold_{k}"] = {
                        "T": round(fd["T"] if cal_flag else 1.0, 5),
                        "params": best_p,
                        "inner_val_constraint_met": met,
                        "inner_val_event_recall": round(best_vm["event_recall"], 4),
                        "inner_val_pure_adl_ep_per_hr": round(best_vm["pure_adl_ep_per_hr"], 2),
                    }
                    fold_rows.append({
                        "ablation": ablation, "method": method, "target": tname, "calibrated": cal_flag,
                        "fold": k, "T": round(fd["T"] if cal_flag else 1.0, 5),
                        "val_constraint_met": met, "params": json.dumps(best_p), **m_te,
                    })
                    oof_store[key].append((fd["te_df"], p_te, pred_te))

    # 5. Compute pooled OOF rows & save exp_p3_fold_metrics.csv
    pooled_rows = []
    full_te_df, full_recs, full_adl_hr = prep_grouped(mc, trials_c2)
    for key, parts in oof_store.items():
        ablation, method, tname = key
        dfs = []
        for te_df, p_te, pred_te in parts:
            d = te_df[["window_index", "trial_id", "window_t0"]].copy()
            d["p_use"] = p_te
            d["pred_use"] = pred_te
            dfs.append(d)
        cat = pd.concat(dfs).sort_values(["trial_id", "window_t0"]).reset_index(drop=True)
        assert (cat["window_index"].to_numpy() == full_te_df["window_index"].to_numpy()).all()
        mp = evaluate_predictions(full_te_df["true_label"].to_numpy(), cat["p_use"].to_numpy(), cat["pred_use"].to_numpy(), full_recs, full_adl_hr)
        sub_f = [r for r in fold_rows if (r["ablation"], r["method"], r["target"]) == key]
        pooled_rows.append({
            "ablation": ablation, "method": method, "target": tname,
            "calibrated": sub_f[0]["calibrated"], "fold": "POOLED",
            "T": round(float(np.mean([r["T"] for r in sub_f])), 4),
            "val_constraint_met": all(r["val_constraint_met"] for r in sub_f),
            "params": "per_fold",
            "ep_per_hr_fold_sd": round(float(np.std([r["pure_adl_ep_per_hr"] for r in sub_f], ddof=1)), 2),
            "ev_rec_fold_min": round(float(np.min([r["event_recall"] for r in sub_f])), 4),
            **mp,
        })

    fold_df = pd.DataFrame(fold_rows)
    pooled_df = pd.DataFrame(pooled_rows)
    all_df = pd.concat([fold_df, pooled_df], ignore_index=True)
    all_df.to_csv(OUT / "exp_p3_fold_metrics.csv", index=False)

    # Save exp_p3_selected_parameters.json
    fp_payload = {"strategy": "strategy_c2", "methods": METHODS, "targets": TARGETS, "thr_grid": THR_GRID.tolist(), "alphas": ALPHAS, "deltas": DELTAS}
    run_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode()).hexdigest()[:24]
    sel_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_fingerprint": run_fp,
        "inner_val_verification": val_verify_log,
        "temperatures_per_fold": {f"fold_{k}": round(fold_data[k]["T"], 6) for k in range(1, 6)},
        "selected_parameters": selected_params,
    }
    (OUT / "exp_p3_selected_parameters.json").write_text(json.dumps(sel_out, indent=2), encoding="utf-8")

    # 6. Save exp_p3_alert_sequences.csv (compact per-window table for key representative configs)
    seq_df = full_te_df[["window_index", "outer_fold", "subject_id", "trial_id", "activity", "is_fall_folder", "window_t0", "window_t1", "true_label"]].copy()
    for col, key in [
        ("p_raw", ("A0_baseline", "orig_val_f1_max", "original")),
        ("pred_orig_f1", ("A0_baseline", "orig_val_f1_max", "original")),
        ("pred_orig_f2", ("A0_baseline", "orig_val_f2_max", "original")),
        ("p_cal", ("A2_calibration_only", "single", "ev98")),
        ("pred_cal_single_ev98", ("A2_calibration_only", "single", "ev98")),
        ("pred_uncal_consec2_ev98", ("A1_temporal_only", "consec2", "ev98")),
        ("pred_cal_consec2_ev98", ("A3_cal_plus_temporal", "consec2", "ev98")),
        ("pred_cal_k2of3_ev98", ("A3_cal_plus_temporal", "k2of3", "ev98")),
        ("pred_cal_ema_ev98", ("A3_cal_plus_temporal", "ema", "ev98")),
        ("pred_cal_ema_hyst_ev98", ("A3_cal_plus_temporal", "ema_hyst", "ev98")),
        ("pred_cal_consec2_ev100", ("A3_cal_plus_temporal", "consec2", "ev100")),
        ("pred_cal_ema_hyst_ev100", ("A3_cal_plus_temporal", "ema_hyst", "ev100")),
    ]:
        dfs = [pd.DataFrame({"window_index": d["window_index"], "p": p, "pr": pr}) for d, p, pr in oof_store[key]]
        cat = pd.concat(dfs).set_index("window_index").loc[seq_df["window_index"]]
        seq_df[col] = cat["p"].to_numpy() if col.startswith("p_") else cat["pr"].to_numpy()
    seq_df.to_csv(OUT / "exp_p3_alert_sequences.csv", index=False)

    # 7. Visualizations (4 concise publication-ready plots)
    # Fig 1: Reliability Diagram (Uncalibrated vs Temperature-Scaled Pooled OOF)
    y_all = seq_df["true_label"].to_numpy()
    p_raw, p_cal = seq_df["p_raw"].to_numpy(), seq_df["p_cal"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for nm, pp, col in [("Uncalibrated C2", p_raw, "#30638e"), ("Temperature-Scaled C2", p_cal, "#d1495b")]:
        bins = np.linspace(0, 1, 11)
        xs, ys = [], []
        for i in range(10):
            m = (pp >= bins[i]) & (pp <= bins[i + 1] if i == 9 else pp < bins[i + 1])
            if m.any():
                xs.append(pp[m].mean()); ys.append(y_all[m].mean())
        ax.plot(xs, ys, marker="o", lw=2, color=col,
                label=f"{nm} (Brier={brier_score_loss(y_all, pp):.4f}, ECE={compute_ece(y_all, pp):.4f})")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Empirical fall fraction")
    ax.set_title("EXP-P3-02: Outer-Test Pooled Reliability Diagram (5 Folds, 15,772 Windows)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(VIZ / "01_reliability_diagram.png", dpi=120); plt.close()

    # Fig 2: Pure-ADL Ep/hr vs Event Recall across all ablations (ev98 & ev100)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, tgt, ttl in zip(axs, ("ev98", "ev100"), ("Target: inner_val Event Recall >= 0.98", "Target: inner_val Event Recall = 1.00")):
        sub = pooled_df[pooled_df["target"].isin(["original", tgt])]
        for _, r in sub.iterrows():
            c = {"A0_baseline": "#555555", "A1_uncal_event_tuned_single": "#7f8c8d", "A1_temporal_only": "#30638e",
                 "A2_calibration_only": "#edae49", "A3_cal_plus_temporal": "#d1495b"}[r["ablation"]]
            mk = "s" if r["ablation"] == "A0_baseline" else ("D" if r["calibrated"] else "o")
            ax.scatter(r["pure_adl_ep_per_hr"], 100 * r["event_recall"], s=75, color=c, marker=mk)
            lbl = f"{r['method']}" + (" (cal)" if r["calibrated"] else "")
            ax.annotate(lbl, (r["pure_adl_ep_per_hr"], 100 * r["event_recall"]), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
        ax.axhline(98.0, color="grey", ls=":", lw=0.9); ax.set_xlabel("Pure-ADL FP episodes / hour (pooled outer test)")
        ax.set_ylabel("Outer-test Event Recall (%)"); ax.set_title(ttl); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(VIZ / "02_pareto_fa_vs_event_recall.png", dpi=120); plt.close()

    # Fig 3: Bar chart comparing 4 key ablations at ev98 & ev100 (best temporal method vs baseline)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    sub98 = pooled_df[(pooled_df["target"] == "ev98") & (pooled_df["ablation"].isin(["A1_temporal_only", "A2_calibration_only", "A3_cal_plus_temporal"]))]
    methods_ord = ["single", "consec2", "k2of3", "ema", "ema_hyst"]
    x = np.arange(len(methods_ord))
    u_vals = [float(pooled_df[(pooled_df["target"] == "ev98") & (~pooled_df["calibrated"]) & (pooled_df["method"] == m)]["pure_adl_ep_per_hr"].iloc[0]) for m in methods_ord]
    c_vals = [float(pooled_df[(pooled_df["target"] == "ev98") & (pooled_df["calibrated"]) & (pooled_df["method"] == m)]["pure_adl_ep_per_hr"].iloc[0]) for m in methods_ord]
    axs[0].bar(x - 0.18, u_vals, 0.36, label="Uncalibrated", color="#30638e")
    axs[0].bar(x + 0.18, c_vals, 0.36, label="Temp-Scaled", color="#d1495b")
    axs[0].axhline(float(pooled_df[pooled_df["method"] == "orig_val_f1_max"]["pure_adl_ep_per_hr"].iloc[0]), color="k", ls="--", lw=1, label="Orig C2 val_f1_max (56.2)")
    axs[0].set_xticks(x); axs[0].set_xticklabels(methods_ord); axs[0].set_ylabel("Pure-ADL Ep/hr"); axs[0].set_title("Pure-ADL FA/hr by Method (ev98 target)"); axs[0].legend(fontsize=8)

    u_lat = [float(pooled_df[(pooled_df["target"] == "ev98") & (~pooled_df["calibrated"]) & (pooled_df["method"] == m)]["latency_median_sec"].iloc[0]) for m in methods_ord]
    c_lat = [float(pooled_df[(pooled_df["target"] == "ev98") & (pooled_df["calibrated"]) & (pooled_df["method"] == m)]["latency_median_sec"].iloc[0]) for m in methods_ord]
    axs[1].bar(x - 0.18, u_lat, 0.36, label="Uncalibrated", color="#30638e")
    axs[1].bar(x + 0.18, c_lat, 0.36, label="Temp-Scaled", color="#d1495b")
    axs[1].set_xticks(x); axs[1].set_xticklabels(methods_ord); axs[1].set_ylabel("Median Detection Latency (s)"); axs[1].set_title("Detection Latency by Method (ev98 target)"); axs[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(VIZ / "03_method_comparison_fa_and_latency.png", dpi=120); plt.close()

    # 8. Verify frozen SHA-256 hashes AFTER
    for rel, h0 in frozen_before.items():
        assert sha256_file(ROOT / rel).lower() == h0.lower(), f"Frozen file modified during run: {rel}"

    # Print concise pooled summary table for immediate report generation
    cols = ["ablation", "method", "target", "events_detected", "event_recall", "pure_adl_ep_per_hr", "ep_per_hr_fold_sd",
            "pure_adl_fa_sec_per_hr", "latency_median_sec", "recall", "precision", "f1", "f2", "brier", "ece", "val_constraint_met"]
    print("\n=== POOLED OUTER-TEST RESULTS (ALL 5 FOLDS, 15,772 WINDOWS) ===")
    print(pooled_df[cols].to_string(index=False))
    print(f"\n[done] elapsed={time.perf_counter()-t_start:.1f}s | fp={run_fp} | frozen_verified={len(frozen_before)}/63 | freeRAM={psutil.virtual_memory().available/1e9:.2f}GB")


if __name__ == "__main__":
    main()
