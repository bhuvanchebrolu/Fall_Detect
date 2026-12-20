"""EXP-P3-04: Read-only CNN Generalization Audit (L0 baseline vs L1 overlap-weighted BCE)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(r"D:\Fall_Detection_Latest")
L0_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase2b" / "strategy_c2" / "completed_folds"
L1_DIR = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_03" / "L1_overlap_weighted_bce" / "completed_folds"
TRIALS_PKL = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache" / "trials_c2.pkl"
FROZEN_HASHES = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_04"
OUT.mkdir(parents=True, exist_ok=True)


def verify_frozen():
    manifest = json.loads(FROZEN_HASHES.read_text(encoding="utf-8"))
    for rel, h0 in manifest.items():
        p = ROOT / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h.lower() == h0.lower(), f"Frozen mismatch: {rel}"
    return len(manifest)


def count_episodes_and_events(df: pd.DataFrame, trials_sub: pd.DataFrame, pred_col: str):
    d = df.sort_values(["trial_id", "window_t0"])
    tr_map = trials_sub.set_index("trial_id")
    adl_hr = float(trials_sub.loc[~trials_sub["is_fall_folder"], "duration_sec"].sum()) / 3600.0
    adl_ep, adl_fp_win, ev_tot, ev_det = 0, 0, 0, 0
    for tid, g in d.groupby("trial_id", sort=False):
        tr = tr_map.loc[tid]
        pr = g[pred_col].to_numpy(dtype=int)
        y = g["true_label"].to_numpy(dtype=int)
        if not bool(tr["is_fall_folder"]):
            adl_fp_win += int(pr.sum())
            if pr.any():
                diff = np.diff(np.concatenate(([0], pr, [0])))
                adl_ep += int((diff == 1).sum())
        elif bool(tr["has_annotated_fall_event"]):
            ev_tot += 1
            if ((y == 1) & (pr == 1)).any():
                ev_det += 1
    return {
        "events_total": ev_tot, "events_detected": ev_det, "events_missed": ev_tot - ev_det,
        "event_recall": ev_det / ev_tot if ev_tot > 0 else np.nan,
        "pure_adl_fp_win": adl_fp_win, "pure_adl_episodes": adl_ep,
        "adl_hours": adl_hr, "pure_adl_ep_per_hr": adl_ep / adl_hr if adl_hr > 0 else np.nan,
    }


def main():
    n_frozen = verify_frozen()
    trials_df = pd.read_pickle(TRIALS_PKL)

    # Load L0 & L1 fold JSONs + OOFs
    fold_rows = []
    oofs = {"L0": [], "L1": []}
    for model, mdir in [("L0", L0_DIR), ("L1", L1_DIR)]:
        for k in range(1, 6):
            fj = json.loads((mdir / f"fold_{k}_complete.json").read_text(encoding="utf-8"))
            df = pd.read_csv(mdir / f"fold_{k}_oof.csv")
            thr_f1 = float(fj["selected_thresholds"]["val_f1_max"])
            df["pred_f1"] = (df["predicted_probability"] >= thr_f1).astype(int)
            df["outer_fold"] = k
            oofs[model].append(df)

            iv = fj["inner_val_metrics"]["val_f1_max"]
            ov = fj["outer_test_metrics"]["val_f1_max"]
            ev_m = fj["outer_test_fp_events"]["val_f1_max"] if model == "L0" else ov
            fold_rows.append({
                "model": model, "fold": k, "best_epoch": fj["best_epoch"], "epochs_run": fj["epochs_run"],
                "best_inner_val_loss": fj["best_inner_val_loss"], "thr_val_f1_max": thr_f1,
                "inner_val_pr_auc": iv["pr_auc"], "outer_test_pr_auc": ov["pr_auc"],
                "pr_auc_gap_val_minus_test": iv["pr_auc"] - ov["pr_auc"],
                "inner_val_f1": iv["f1"], "outer_test_f1": ov["f1"],
                "f1_gap_val_minus_test": iv["f1"] - ov["f1"],
                "outer_test_recall": ov["recall"], "outer_test_precision": ov["precision"],
                "outer_test_event_recall": ev_m["event_recall"],
                "outer_test_events_missed": int(ev_m["fall_events_total"] - ev_m["fall_events_detected"]) if model == "L0" else int(ev_m["events_missed"]),
                "outer_test_pure_adl_ep_per_hr": ev_m["episode_fa_per_hour_pure_adl"] if model == "L0" else ev_m["pure_adl_ep_per_hr"],
            })

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT / "fold_level_metrics.csv", index=False)

    # Subject-level metrics (val_f1_max)
    subj_rows = []
    for model in ("L0", "L1"):
        cat = pd.concat(oofs[model], ignore_index=True)
        tot_adl_fp = int(cat.loc[~cat["is_fall_folder"], "pred_f1"].sum())
        for sid, g in cat.groupby("subject_id"):
            y = g["true_label"].to_numpy(dtype=int)
            p = g["predicted_probability"].to_numpy(dtype=float)
            pr = g["pred_f1"].to_numpy(dtype=int)
            tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
            pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan
            rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            f1 = 2 * prec * rec / (prec + rec) if (pd.notna(prec) and pd.notna(rec) and (prec + rec) > 0) else np.nan
            ev = count_episodes_and_events(g, trials_df[trials_df["subject_id"] == sid], "pred_f1")
            subj_rows.append({
                "model": model, "subject_id": int(sid), "cohort": "young" if sid <= 14 else "elder",
                "outer_fold": int(g["outer_fold"].iloc[0]), "n_windows": len(g),
                "tp": int(tp), "fp": int(fp), "fn": int(fn),
                "recall": rec, "precision": prec, "f1": f1, "pr_auc": pr_auc,
                **ev, "share_of_all_pure_adl_fp_pct": 100.0 * ev["pure_adl_fp_win"] / max(tot_adl_fp, 1),
            })
    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(OUT / "subject_level_metrics.csv", index=False)

    # Activity-level error analysis (F01-F08 and D01-D11)
    act_rows = []
    for model in ("L0", "L1"):
        cat = pd.concat(oofs[model], ignore_index=True)
        tot_adl_fp = int(cat.loc[~cat["is_fall_folder"], "pred_f1"].sum())
        for act, g in cat.groupby("activity"):
            is_fall = act.startswith("F")
            tr_sub = trials_df[trials_df["activity"] == act]
            y = g["true_label"].to_numpy(dtype=int)
            p = g["predicted_probability"].to_numpy(dtype=float)
            pr = g["pred_f1"].to_numpy(dtype=int)
            ev = count_episodes_and_events(g, tr_sub, "pred_f1")
            if is_fall:
                pos = g[g["true_label"] == 1]
                win_rec = float(pos["pred_f1"].mean())
                pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan
                act_rows.append({
                    "model": model, "activity": act, "type": "fall", "n_recordings": int(len(tr_sub)),
                    "n_windows": len(g), "events_total": ev["events_total"], "events_missed": ev["events_missed"],
                    "event_recall": ev["event_recall"], "fall_window_recall": win_rec, "pr_auc": pr_auc,
                    "pure_adl_fp_win": 0, "pure_adl_fp_rate_pct": np.nan, "pure_adl_episodes": 0,
                    "pure_adl_ep_per_hr": np.nan, "share_of_pure_adl_fp_pct": 0.0,
                })
            else:
                act_rows.append({
                    "model": model, "activity": act, "type": "adl", "n_recordings": int(len(tr_sub)),
                    "n_windows": len(g), "events_total": 0, "events_missed": 0, "event_recall": np.nan,
                    "fall_window_recall": np.nan, "pr_auc": np.nan,
                    "pure_adl_fp_win": ev["pure_adl_fp_win"], "pure_adl_fp_rate_pct": 100.0 * ev["pure_adl_fp_win"] / len(g),
                    "pure_adl_episodes": ev["pure_adl_episodes"], "pure_adl_ep_per_hr": ev["pure_adl_ep_per_hr"],
                    "share_of_pure_adl_fp_pct": 100.0 * ev["pure_adl_fp_win"] / max(tot_adl_fp, 1),
                })
    act_df = pd.DataFrame(act_rows)
    act_df.to_csv(OUT / "activity_error_analysis.csv", index=False)

    verify_frozen()

    print("=== 1. FOLD-LEVEL GENERALIZATION GAP (inner_val - outer_test) ===")
    print(fold_df[["model", "fold", "best_epoch", "epochs_run", "inner_val_pr_auc", "outer_test_pr_auc",
                   "pr_auc_gap_val_minus_test", "outer_test_event_recall", "outer_test_pure_adl_ep_per_hr"]].to_string(index=False))

    print("\n=== 2. TOP 6 SUBJECTS BY PURE-ADL FP SHARE (L1 vs L0) ===")
    s1 = subj_df[subj_df["model"] == "L1"].sort_values("pure_adl_fp_win", ascending=False).head(6)
    s0 = subj_df[subj_df["model"] == "L0"].set_index("subject_id")
    for _, r in s1.iterrows():
        r0 = s0.loc[r["subject_id"]]
        print(f"  U{int(r['subject_id']):02d} ({r['cohort']}, F{int(r['outer_fold'])}): L0={int(r0['pure_adl_fp_win'])}w ({r0['pure_adl_ep_per_hr']:.1f} ep/h, {r0['share_of_all_pure_adl_fp_pct']:.1f}%) -> "
              f"L1={int(r['pure_adl_fp_win'])}w ({r['pure_adl_ep_per_hr']:.1f} ep/h, {r['share_of_all_pure_adl_fp_pct']:.1f}%)")

    print("\n=== 3. WORST HELD-OUT FALL SUBJECTS BY PR-AUC (L1 vs L0) ===")
    yf1 = subj_df[(subj_df["model"] == "L1") & (subj_df["cohort"] == "young")].sort_values("pr_auc")
    for _, r in yf1.head(5).iterrows():
        r0 = s0.loc[r["subject_id"]]
        print(f"  U{int(r['subject_id']):02d} (F{int(r['outer_fold'])}): PR-AUC L0={r0['pr_auc']:.4f} -> L1={r['pr_auc']:.4f} | EvRec L0={r0['event_recall']:.2f} -> L1={r['event_recall']:.2f}")

    print("\n=== 4. TOP 6 ADL ACTIVITIES BY PURE-ADL EP/HR (L1 vs L0) ===")
    a1 = act_df[(act_df["model"] == "L1") & (act_df["type"] == "adl")].sort_values("pure_adl_ep_per_hr", ascending=False).head(6)
    a0 = act_df[(act_df["model"] == "L0") & (act_df["type"] == "adl")].set_index("activity")
    for _, r in a1.iterrows():
        r0 = a0.loc[r["activity"]]
        print(f"  {r['activity']}: L0={int(r0['pure_adl_fp_win'])}w ({r0['pure_adl_ep_per_hr']:.1f} ep/h) -> L1={int(r['pure_adl_fp_win'])}w ({r['pure_adl_ep_per_hr']:.1f} ep/h, {r['share_of_pure_adl_fp_pct']:.1f}% share)")

    print("\n=== 5. FALL ACTIVITIES (L1 vs L0) ===")
    f1 = act_df[(act_df["model"] == "L1") & (act_df["type"] == "fall")].sort_values("fall_window_recall")
    f0 = act_df[(act_df["model"] == "L0") & (act_df["type"] == "fall")].set_index("activity")
    for _, r in f1.iterrows():
        r0 = f0.loc[r["activity"]]
        print(f"  {r['activity']}: WinRec L0={r0['fall_window_recall']:.3f} -> L1={r['fall_window_recall']:.3f} | Missed L0={int(r0['events_missed'])} -> L1={int(r['events_missed'])} | PR-AUC L0={r0['pr_auc']:.4f} -> L1={r['pr_auc']:.4f}")

    print(f"\n[done] frozen_verified={n_frozen}/63")


if __name__ == "__main__":
    main()
