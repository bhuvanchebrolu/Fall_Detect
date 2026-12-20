"""EXP-P3-07: Strictly Read-Only InceptionLite_L1 Generalization Stress Audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(r"D:\Fall_Detection_Latest")
INC_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_06" / "completed_folds"
L1_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_03" / "L1_overlap_weighted_bce" / "completed_folds"
SHARED_FOLDS = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "shared_subject_folds.json"
TRIALS_PKL = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache" / "trials_c2.pkl"
FROZEN_HASHES = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_07"
OUT.mkdir(parents=True, exist_ok=True)


def verify_frozen():
    manifest = json.loads(FROZEN_HASHES.read_text(encoding="utf-8"))
    for rel, h0 in manifest.items():
        h = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert h.lower() == h0.lower(), f"Frozen mismatch: {rel}"
    return len(manifest)


def count_ep_ev(df: pd.DataFrame, trials_sub: pd.DataFrame, pred_col: str):
    d = df.sort_values(["trial_id", "window_t0"])
    tr_map = trials_sub.set_index("trial_id")
    adl_hr = float(trials_sub.loc[~trials_sub["is_fall_folder"], "duration_sec"].sum()) / 3600.0
    adl_ep, adl_fp_w, ev_tot, ev_det = 0, 0, 0, 0
    for tid, g in d.groupby("trial_id", sort=False):
        tr = tr_map.loc[tid]
        pr = g[pred_col].to_numpy(dtype=int)
        y = g["true_label"].to_numpy(dtype=int)
        if not bool(tr["is_fall_folder"]):
            adl_fp_w += int(pr.sum())
            if pr.any():
                adl_ep += int((np.diff(np.concatenate(([0], pr, [0]))) == 1).sum())
        elif bool(tr["has_annotated_fall_event"]):
            ev_tot += 1
            if ((y == 1) & (pr == 1)).any():
                ev_det += 1
    return {
        "events_total": ev_tot, "events_detected": ev_det, "events_missed": ev_tot - ev_det,
        "event_recall": ev_det / ev_tot if ev_tot > 0 else np.nan,
        "pure_adl_fp_win": adl_fp_w, "pure_adl_episodes": adl_ep,
        "adl_hours": adl_hr, "pure_adl_ep_per_hr": adl_ep / adl_hr if adl_hr > 0 else np.nan,
    }


def main():
    n_frozen = verify_frozen()
    trials_df = pd.read_pickle(TRIALS_PKL)
    folds_meta = json.loads(SHARED_FOLDS.read_text(encoding="utf-8"))
    folds_meta = folds_meta.get("folds", folds_meta)

    # 1. Load & verify zero subject/recording/window leakage
    oofs = {"InceptionLite_L1": [], "BaselineCNN_L1": []}
    fold_gaps = []
    seen_win, seen_trials, seen_subjs = set(), set(), set()

    for mname, mdir in [("InceptionLite_L1", INC_DIR), ("BaselineCNN_L1", L1_DIR)]:
        for k in range(1, 6):
            fj = json.loads((mdir / f"fold_{k}_complete.json").read_text(encoding="utf-8"))
            df = pd.read_csv(mdir / f"fold_{k}_oof.csv")
            df["outer_fold"] = k
            oofs[mname].append(df)

            if mname == "InceptionLite_L1":
                fm = folds_meta[str(k)]
                s_tr, s_val, s_te = set(fm["inner_train_subjects"]), set(fm["inner_val_subjects"]), set(fm["outer_test_subjects"])
                assert s_tr.isdisjoint(s_val) and s_tr.isdisjoint(s_te) and s_val.isdisjoint(s_te)
                assert set(df["subject_id"].unique()) == s_te
                w_set, t_set = set(df["window_index"].tolist()), set(df["trial_id"].tolist())
                assert seen_win.isdisjoint(w_set) and seen_trials.isdisjoint(t_set) and seen_subjs.isdisjoint(s_te)
                seen_win |= w_set; seen_trials |= t_set; seen_subjs |= s_te

            iv, ov = fj["inner_val_metrics"]["val_f1_max"], fj["outer_test_metrics"]["val_f1_max"]
            fold_gaps.append({
                "model": mname, "fold": k, "best_epoch": fj["best_epoch"], "epochs_run": fj["epochs_run"],
                "best_inner_val_loss": fj["best_inner_val_loss"],
                "val_pr_auc": iv["pr_auc"], "test_pr_auc": ov["pr_auc"], "pr_gap_val_minus_test": iv["pr_auc"] - ov["pr_auc"],
                "val_f1": iv["f1"], "test_f1": ov["f1"], "f1_gap_val_minus_test": iv["f1"] - ov["f1"],
                "test_ev_rec_f1": ov["event_recall"], "test_ep_hr_f1": ov["pure_adl_ep_per_hr"],
                "test_ev_rec_ev100": fj["outer_test_metrics"]["val_ev100"]["event_recall"],
                "test_ep_hr_ev100": fj["outer_test_metrics"]["val_ev100"]["pure_adl_ep_per_hr"],
            })

    assert len(seen_win) == 15772 and len(seen_trials) == 969 and len(seen_subjs) == 25
    cat_inc = pd.concat(oofs["InceptionLite_L1"], ignore_index=True)
    cat_l1 = pd.concat(oofs["BaselineCNN_L1"], ignore_index=True)

    # 2. Subject-level metrics (val_f1_max and val_ev100)
    subj_rows = []
    for mname, cat in [("InceptionLite_L1", cat_inc), ("BaselineCNN_L1", cat_l1)]:
        for op, pcol in [("val_f1_max", "pred_val_f1_max"), ("val_ev100", "pred_val_ev100")]:
            for sid, g in cat.groupby("subject_id"):
                y, p, pr = g["true_label"].to_numpy(int), g["predicted_probability"].to_numpy(float), g[pcol].to_numpy(int)
                tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
                pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan
                rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
                prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
                f1 = 2 * prec * rec / (prec + rec) if (pd.notna(prec) and pd.notna(rec) and (prec + rec) > 0) else np.nan
                ev = count_ep_ev(g, trials_df[trials_df["subject_id"] == sid], pcol)
                subj_rows.append({
                    "model": mname, "op": op, "subject_id": int(sid), "cohort": "young" if sid <= 14 else "elder",
                    "outer_fold": int(g["outer_fold"].iloc[0]), "tp": int(tp), "fp": int(fp), "fn": int(fn),
                    "recall": rec, "precision": prec, "f1": f1, "pr_auc": pr_auc, **ev,
                })
    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(OUT / "subject_level_metrics.csv", index=False)

    # 3. Fall-type metrics (F01-F08)
    ft_rows = []
    for mname, cat in [("InceptionLite_L1", cat_inc), ("BaselineCNN_L1", cat_l1)]:
        for act in sorted(a for a in cat["activity"].unique() if a.startswith("F")):
            g = cat[cat["activity"] == act]
            tr_sub = trials_df[trials_df["activity"] == act]
            y, p = g["true_label"].to_numpy(int), g["predicted_probability"].to_numpy(float)
            pr_auc = float(average_precision_score(y, p))
            ev_f1 = count_ep_ev(g, tr_sub, "pred_val_f1_max")
            ev_100 = count_ep_ev(g, tr_sub, "pred_val_ev100")
            pos = g[g["true_label"] == 1]
            ft_rows.append({
                "model": mname, "fall_type": act, "n_events": ev_f1["events_total"], "pr_auc": pr_auc,
                "f1_ev_detected": ev_f1["events_detected"], "f1_ev_missed": ev_f1["events_missed"], "f1_win_recall": float(pos["pred_val_f1_max"].mean()),
                "ev100_ev_detected": ev_100["events_detected"], "ev100_ev_missed": ev_100["events_missed"], "ev100_win_recall": float(pos["pred_val_ev100"].mean()),
            })
    ft_df = pd.DataFrame(ft_rows)
    ft_df.to_csv(OUT / "fall_type_metrics.csv", index=False)

    # 4. Confidence distributions (true falls, missed fall windows, hard ADLs D05/D08/D07/D09, other ADLs)
    conf_rows = []
    for mname, cat in [("InceptionLite_L1", cat_inc), ("BaselineCNN_L1", cat_l1)]:
        groups_conf = [
            ("true_fall_detected_f1", cat[(cat["true_label"] == 1) & (cat["pred_val_f1_max"] == 1)]),
            ("true_fall_missed_f1", cat[(cat["true_label"] == 1) & (cat["pred_val_f1_max"] == 0)]),
            ("hard_adl_D05", cat[cat["activity"] == "D05"]),
            ("hard_adl_D08", cat[cat["activity"] == "D08"]),
            ("hard_adl_D07", cat[cat["activity"] == "D07"]),
            ("hard_adl_D09", cat[cat["activity"] == "D09"]),
            ("other_adls", cat[(~cat["is_fall_folder"]) & (~cat["activity"].isin(["D05", "D08", "D07", "D09"]))]),
        ]
        for gname, sub in groups_conf:
            p = sub["predicted_probability"].to_numpy(float)
            conf_rows.append({
                "model": mname, "group": gname, "n_windows": len(sub),
                "mean": float(np.mean(p)), "std": float(np.std(p)),
                "p10": float(np.percentile(p, 10)), "median": float(np.median(p)),
                "p90": float(np.percentile(p, 90)), "p95": float(np.percentile(p, 95)),
                "pct_ge_0.50": float(100 * np.mean(p >= 0.50)), "pct_ge_0.90": float(100 * np.mean(p >= 0.90)),
            })
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(OUT / "confidence_analysis.csv", index=False)

    # 5. Subject-clustered bootstrap 95% CIs (B=2000, resampling 25 subjects with replacement)
    rng = np.random.default_rng(42)
    B = 2000
    subjs = sorted(cat_inc["subject_id"].unique().tolist())
    # Pre-group per subject for fast bootstrap
    pre = {}
    for mname, cat in [("InceptionLite_L1", cat_inc), ("BaselineCNN_L1", cat_l1)]:
        pre[mname] = {}
        for s in subjs:
            g = cat[cat["subject_id"] == s]
            ts = trials_df[trials_df["subject_id"] == s]
            e_f1 = count_ep_ev(g, ts, "pred_val_f1_max")
            e_100 = count_ep_ev(g, ts, "pred_val_ev100")
            y, p = g["true_label"].to_numpy(int), g["predicted_probability"].to_numpy(float)
            tn1, fp1, fn1, tp1 = confusion_matrix(y, g["pred_val_f1_max"].to_numpy(int), labels=[0, 1]).ravel()
            tn2, fp2, fn2, tp2 = confusion_matrix(y, g["pred_val_ev100"].to_numpy(int), labels=[0, 1]).ravel()
            pre[mname][s] = {
                "y": y, "p": p,
                "tp1": tp1, "fp1": fp1, "fn1": fn1, "ev_tot": e_f1["events_total"], "ev_det1": e_f1["events_detected"], "ep1": e_f1["pure_adl_episodes"],
                "tp2": tp2, "fp2": fp2, "fn2": fn2, "ev_det2": e_100["events_detected"], "ep2": e_100["pure_adl_episodes"],
                "adl_hr": e_f1["adl_hours"],
            }

    boot_rows = []
    boot_samples = {m: {k: [] for k in ("pr_auc", "f1_f1", "ev_f1", "ep_hr_f1", "f1_ev100", "ev_ev100", "ep_hr_ev100")} for m in ("InceptionLite_L1", "BaselineCNN_L1")}
    for _ in range(B):
        draw = rng.choice(subjs, size=len(subjs), replace=True)
        for m in ("InceptionLite_L1", "BaselineCNN_L1"):
            ys = np.concatenate([pre[m][s]["y"] for s in draw])
            ps = np.concatenate([pre[m][s]["p"] for s in draw])
            if len(np.unique(ys)) < 2:
                continue
            pr_auc = average_precision_score(ys, ps)
            tp1 = sum(pre[m][s]["tp1"] for s in draw); fp1 = sum(pre[m][s]["fp1"] for s in draw); fn1 = sum(pre[m][s]["fn1"] for s in draw)
            tp2 = sum(pre[m][s]["tp2"] for s in draw); fp2 = sum(pre[m][s]["fp2"] for s in draw); fn2 = sum(pre[m][s]["fn2"] for s in draw)
            ev_t = sum(pre[m][s]["ev_tot"] for s in draw); adl_h = sum(pre[m][s]["adl_hr"] for s in draw)
            boot_samples[m]["pr_auc"].append(pr_auc)
            boot_samples[m]["f1_f1"].append(2 * tp1 / max(2 * tp1 + fp1 + fn1, 1))
            boot_samples[m]["ev_f1"].append(sum(pre[m][s]["ev_det1"] for s in draw) / max(ev_t, 1))
            boot_samples[m]["ep_hr_f1"].append(sum(pre[m][s]["ep1"] for s in draw) / max(adl_h, 1e-6))
            boot_samples[m]["f1_ev100"].append(2 * tp2 / max(2 * tp2 + fp2 + fn2, 1))
            boot_samples[m]["ev_ev100"].append(sum(pre[m][s]["ev_det2"] for s in draw) / max(ev_t, 1))
            boot_samples[m]["ep_hr_ev100"].append(sum(pre[m][s]["ep2"] for s in draw) / max(adl_h, 1e-6))

    for metric in ("pr_auc", "f1_f1", "ev_f1", "ep_hr_f1", "f1_ev100", "ev_ev100", "ep_hr_ev100"):
        a = np.array(boot_samples["InceptionLite_L1"][metric])
        b = np.array(boot_samples["BaselineCNN_L1"][metric])
        d = a - b
        boot_rows.append({
            "metric": metric,
            "Inc_mean": float(a.mean()), "Inc_ci_lo": float(np.percentile(a, 2.5)), "Inc_ci_hi": float(np.percentile(a, 97.5)),
            "CNN_mean": float(b.mean()), "CNN_ci_lo": float(np.percentile(b, 2.5)), "CNN_ci_hi": float(np.percentile(b, 97.5)),
            "diff_Inc_minus_CNN_mean": float(d.mean()), "diff_ci_lo": float(np.percentile(d, 2.5)), "diff_ci_hi": float(np.percentile(d, 97.5)),
            "prob_Inc_gt_CNN": float(np.mean(d > 0)),
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "bootstrap_confidence_intervals.csv", index=False)

    verify_frozen()
    print("=== 1. LEAKAGE CHECK: 15,772 windows, 969 trials, 25 subjects strictly disjoint across all 5 folds ===")
    print("\n=== 2. FOLD-LEVEL GENERALIZATION GAP (inner_val - outer_test) ===")
    print(pd.DataFrame(fold_gaps)[["model", "fold", "best_epoch", "epochs_run", "val_pr_auc", "test_pr_auc", "pr_gap_val_minus_test", "test_ev_rec_f1", "test_ep_hr_f1", "test_ev_rec_ev100", "test_ep_hr_ev100"]].to_string(index=False))
    print("\n=== 3. SUBJECT-CLUSTERED BOOTSTRAP 95% CIs (B=2000, 25 subjects) ===")
    print(boot_df.to_string(index=False))
    print("\n=== 4. CONFIDENCE ANALYSIS (InceptionLite_L1) ===")
    print(conf_df[conf_df["model"] == "InceptionLite_L1"][["group", "n_windows", "mean", "median", "p90", "pct_ge_0.50", "pct_ge_0.90"]].to_string(index=False))
    print(f"\n[done] frozen_verified={n_frozen}/63")


if __name__ == "__main__":
    main()
