"""Phase 3 / Task 1 - Step 1: freeze-hash, verify OOF->recording mapping, build master window tables.

READ-ONLY with respect to Phase 2B artifacts. No TensorFlow import, no checkpoint loading, no training.
Outputs go only to phase3/error_analysis/ (and its _cache/ subfolder).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(r"D:\Fall_Detection_Latest")
sys.path.insert(0, str(ROOT / "environment"))
import phase2b_runner as R  # noqa: E402  (only uses its pure-numpy preprocessing helpers)

EXP = ROOT / "fall_detection_experiments" / "experiments" / "phase2b"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis"
CACHE = OUT / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)

try:
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

ACT_NAMES = {
    "D01": "Walking", "D02": "Jogging", "D03": "Walking up/downstairs",
    "D04": "Sit on chair, wait, get up", "D05": "Sit, attempt to get up, collapse into chair",
    "D06": "Crouch, tie shoes, get up", "D07": "Stumble while walking",
    "D08": "Gentle jump (reach high object)", "D09": "Hit table with hand",
    "D10": "Clapping hands", "D11": "Open/close door",
    "F01": "Fall fwd walking (slip)", "F02": "Lateral fall walking (slip)",
    "F03": "Fall bwd walking (slip)", "F04": "Fall fwd walking (trip)",
    "F05": "Fall bwd trying to sit", "F06": "Fall fwd sitting (faint)",
    "F07": "Fall bwd sitting (faint)", "F08": "Lateral fall sitting (faint)",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_files() -> list[Path]:
    files = [p for p in EXP.rglob("*") if p.is_file()]
    files += list((ROOT / "reports").glob("phase2b_*"))
    files += list((ROOT / "configs").glob("*.json"))
    files += [p for p in (ROOT / "fall_detection_experiments" / "baseline").rglob("*") if p.is_file()]
    files += [ROOT / "notebookee6a96e8db (2).ipynb", ROOT / "model_data (3) (1).h"]
    return sorted(set(files))


def main():
    t_all = time.perf_counter()
    # ------------------------------------------------------------------ freeze hashes (before)
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in frozen_files()}
    (OUT / "frozen_artifact_hashes_before.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[freeze] hashed {len(manifest)} frozen files")

    # ------------------------------------------------------------------ load OOF
    oof = {}
    for sid in ("strategy_a", "strategy_c2"):
        agg = pd.read_csv(EXP / sid / "oof_predictions.csv")
        parts = [pd.read_csv(EXP / sid / "completed_folds" / f"fold_{i}_oof.csv") for i in range(1, 6)]
        cat = pd.concat(parts).sort_values("window_index").reset_index(drop=True)
        same = agg.sort_values("window_index").reset_index(drop=True).equals(cat)
        print(f"[oof] {sid}: rows={len(agg)} unique_window_index={agg['window_index'].nunique()} "
              f"agg==concat(5 fold CSVs): {same}")
        assert same and len(agg) == 15772 and agg["window_index"].nunique() == 15772
        oof[sid] = agg.sort_values("window_index").reset_index(drop=True)

    folds_json = json.loads((EXP / "shared_subject_folds.json").read_text(encoding="utf-8"))
    folds_json = folds_json.get("folds", folds_json)
    fold_json = {s: [json.loads((EXP / s / "completed_folds" / f"fold_{i}_complete.json").read_text()) for i in range(1, 6)]
                 for s in ("strategy_a", "strategy_c2")}

    # ------------------------------------------------------------------ rebuild datasets & verify mapping
    report = {}
    masters = {}
    for sid, cfg_name in (("strategy_a", "strategy_a.json"), ("strategy_c2", "strategy_c2.json")):
        cfg = json.loads((ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        D = R.build_dataset_for_config(cfg)
        print(f"[rebuild] {sid}: X={D['X'].shape} in {time.perf_counter()-t0:.1f}s")
        o = oof[sid]
        chk = {
            "trial_id_equal": bool((o["trial_id"].to_numpy() == D["win_trial_ids"]).all()),
            "window_t0_allclose": bool(np.allclose(o["window_t0"].to_numpy(), D["win_t0"], atol=1e-9)),
            "window_t1_allclose": bool(np.allclose(o["window_t1"].to_numpy(), D["win_t1"], atol=1e-9)),
            "label_equal": bool((o["true_label"].to_numpy() == D["y"]).all()),
            "subject_equal": bool((o["subject_id"].to_numpy() == D["groups"]).all()),
            "activity_equal": bool((o["activity"].to_numpy() == D["acts"]).all()),
            "is_fall_folder_equal": bool((o["is_fall_folder"].to_numpy() == D["win_is_fall_folder"]).all()),
        }
        # activity <-> folder <-> trial prefix and subject parse
        prefix_ok = bool((o["trial_id"].str.split("/").str[0].to_numpy() == o["activity"].to_numpy()).all())
        subj_ok = bool((o["trial_id"].map(lambda t: R.parse_subject_id(t.split("/")[1])).to_numpy() == o["subject_id"].to_numpy()).all())
        fallfolder_ok = bool((o["activity"].str.upper().str.startswith("F").to_numpy() == o["is_fall_folder"].to_numpy()).all())
        chk.update({"trial_prefix_equals_activity": prefix_ok, "trial_subject_parse_equals_subject": subj_ok,
                    "fall_folder_flag_consistent": fallfolder_ok})

        # outer-fold membership vs frozen folds + fold JSON
        mem_ok = True
        for k in range(1, 6):
            test_subj = set(folds_json[str(k)]["outer_test_subjects"])
            assert test_subj == set(fold_json[sid][k - 1]["outer_test_subjects"])
            sub = set(o.loc[o["outer_fold"] == k, "subject_id"].unique())
            mem_ok &= (sub == test_subj)
        chk["outer_fold_membership_matches_frozen_folds"] = bool(mem_ok)
        chk["each_subject_in_exactly_one_outer_fold"] = bool((o.groupby("subject_id")["outer_fold"].nunique() == 1).all())

        # predictions reproduce thresholds and per-fold stored confusion counts
        pr = o["predicted_probability"].to_numpy()
        thr_ok, cm_ok = True, True
        for k in range(1, 6):
            fj = fold_json[sid][k - 1]
            sel = o["outer_fold"] == k
            t1, t2 = fj["selected_thresholds"]["val_f1_max"], fj["selected_thresholds"]["val_f2_max"]
            thr_ok &= bool(np.allclose(o.loc[sel, "selected_threshold"], t1)) and bool(np.allclose(o.loc[sel, "val_f2_threshold"], t2))
            thr_ok &= bool((o.loc[sel, "predicted_class"].to_numpy() == (pr[sel] >= t1)).all())
            thr_ok &= bool((o.loc[sel, "predicted_class_f2"].to_numpy() == (pr[sel] >= t2)).all())
            thr_ok &= bool((o.loc[sel, "predicted_class_ref_045"].to_numpy() == (pr[sel] >= 0.45)).all())
            y = o.loc[sel, "true_label"].to_numpy()
            p = o.loc[sel, "predicted_class"].to_numpy()
            tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
            fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
            m = fj["outer_test_metrics"]["val_f1_max"]
            cm_ok &= (tp, fp, fn, tn) == (m["tp"], m["fp"], m["fn"], m["tn"])
        chk["pred_columns_reproduce_thresholds"] = bool(thr_ok)
        chk["fold_confusion_counts_reproduce_fold_json"] = bool(cm_ok)

        # annotation mapping
        ts_lut = R.load_ts_lookup(ROOT / "data/weda-dataset/dataset/fall_timestamps.csv")
        tr = D["trials_df"].copy()
        fall_trials = tr[tr["is_fall_folder"]]
        keys_ann = {f"{a}/{b}" for (a, b) in ts_lut}
        chk["annotation_rows"] = len(ts_lut)
        chk["fall_trials_in_dataset"] = int(len(fall_trials))
        chk["annotation_keys_equal_fall_trials"] = bool(keys_ann == set(fall_trials["trial_id"]))
        chk["fall_trials_with_zero_label1_windows"] = int((fall_trials["n_fall_windows"] == 0).sum())
        chk["adl_trials"] = int((~tr["is_fall_folder"]).sum())
        chk["adl_trials_with_label1_windows"] = int(((~tr["is_fall_folder"]) & (tr["n_fall_windows"] > 0)).sum())
        # source files exist (standard accel+gyro only)
        dir50 = ROOT / "data/weda-dataset/dataset/50Hz"
        chk["all_trial_source_files_exist"] = bool(all((dir50 / t.split("/")[0] / f"{t.split('/')[1]}_accel.csv").is_file()
                                                       and (dir50 / t.split("/")[0] / f"{t.split('/')[1]}_gyro.csv").is_file()
                                                       for t in tr["trial_id"]))
        chk["activity_folders_in_dataset"] = sorted(p.name for p in dir50.iterdir() if p.is_dir())
        report[sid] = chk
        for k_, v_ in chk.items():
            print(f"   {k_}: {v_}")
        assert all(v for k_, v in chk.items() if isinstance(v, bool)), f"Mapping verification FAILED for {sid}"

        # master table
        o = o.copy()
        o["widx"] = o.groupby("trial_id").cumcount()
        o["n_win_trial"] = o.groupby("trial_id")["widx"].transform("max") + 1
        masters[sid] = (o, D)

    # A vs C2 pairing check
    oa, oc = masters["strategy_a"][0], masters["strategy_c2"][0]
    pair = {
        "same_trial_sequence": bool((oa["trial_id"].to_numpy() == oc["trial_id"].to_numpy()).all()),
        "same_widx": bool((oa["widx"].to_numpy() == oc["widx"].to_numpy()).all()),
        "label_agreement_pct": float((oa["true_label"].to_numpy() == oc["true_label"].to_numpy()).mean() * 100),
        "n_label_mismatch_windows": int((oa["true_label"].to_numpy() != oc["true_label"].to_numpy()).sum()),
        "max_abs_t0_diff_sec": float(np.abs(oa["window_t0"].to_numpy() - oc["window_t0"].to_numpy()).max()),
        "median_abs_t0_diff_sec": float(np.median(np.abs(oa["window_t0"].to_numpy() - oc["window_t0"].to_numpy()))),
        "same_outer_fold": bool((oa["outer_fold"].to_numpy() == oc["outer_fold"].to_numpy()).all()),
    }
    report["pairing_A_vs_C2"] = pair
    print("[pairing]", pair)
    assert pair["same_trial_sequence"] and pair["same_widx"] and pair["same_outer_fold"]

    # ------------------------------------------------------------------ build + cache C2/A master tables
    Dc = masters["strategy_c2"][1]
    X = Dc["X"]
    A, G = X[:, :, 6], X[:, :, 7]
    pk_idx = A.argmax(axis=1)
    feats = pd.DataFrame({
        "peak_A": A.max(1), "min_A": A.min(1), "mean_A": A.mean(1), "std_A": A.std(1),
        "range_A": A.max(1) - A.min(1), "peak_G": G.max(1), "mean_G": G.mean(1), "std_G": G.std(1),
        "peak_pos": pk_idx / (X.shape[1] - 1),
        "jerk_max": np.abs(np.diff(A, axis=1)).max(1) * 50.0,
    })
    post, pre_min = np.full(len(X), np.nan), np.empty(len(X))
    for i in range(len(X)):
        k = pk_idx[i]
        pre_min[i] = A[i, : k + 1].min()
        if X.shape[1] - (k + 25) >= 10:
            post[i] = A[i, k + 25:].std()
    feats["post_peak_std_A"] = post
    feats["pre_peak_min_A"] = pre_min

    ts_lut = R.load_ts_lookup(ROOT / "data/weda-dataset/dataset/fall_timestamps.csv")
    tr = Dc["trials_df"].copy()
    tr["fall_code"] = np.where(tr["is_fall_folder"], tr["activity"], "")
    ann = {f"{a}/{b}": v for (a, b), v in ts_lut.items()}

    mc = oc.copy().join(feats)
    ma = oa.copy()
    for m in (mc, ma):
        m["activity_name"] = m["activity"].map(ACT_NAMES)
        m["group"] = np.where(m["subject_id"] <= 14, "young", "elder")
        fs = m["trial_id"].map(lambda t: ann.get(t, (np.nan, np.nan))[0])
        fe = m["trial_id"].map(lambda t: ann.get(t, (np.nan, np.nan))[1])
        m["ann_start"], m["ann_end"] = fs, fe
        ov = (np.minimum(m["window_t1"], fe) - np.maximum(m["window_t0"], fs)).clip(lower=0)
        m["overlap_frac"] = (ov / (m["window_t1"] - m["window_t0"])).where(fs.notna(), 0.0)
        m["center_rel_ann"] = (0.5 * (m["window_t0"] + m["window_t1"]) - fs) / (fe - fs)
    mc.to_pickle(CACHE / "master_c2.pkl")
    ma.to_pickle(CACHE / "master_a.pkl")
    tr.to_pickle(CACHE / "trials_c2.pkl")
    Da_tr = masters["strategy_a"][1]["trials_df"]
    Da_tr.to_pickle(CACHE / "trials_a.pkl")
    np.save(CACHE / "X_c2.npy", X)
    json.dump({k: ({kk: vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in report.items()},
              open(OUT / "mapping_verification.json", "w"), indent=1)
    print(f"[done] master tables cached in {CACHE} ({time.perf_counter()-t_all:.1f}s) | free RAM {psutil.virtual_memory().available/1e9:.2f} GB")


if __name__ == "__main__":
    main()
