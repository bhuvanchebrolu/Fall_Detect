"""EXP-P3-13C — L2 Safety and Operating-Point Audit (Strictly Read-Only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Fall_Detection_Latest")
EA_CACHE = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "_cache"
FROZEN_MANIFEST = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
P11C_PRED = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11c" / "trial_level_predictions.csv"
P13B = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_13b"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_13c"
OUT.mkdir(parents=True, exist_ok=True)


def verify_hashes(label: str):
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mm = sum(1 for rel, exp in manifest.items() if not (ROOT / rel).exists() or hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != exp)
    assert mm == 0, f"Frozen manifest ({label}) mismatch: {mm}"
    p11c_h = hashlib.sha256(P11C_PRED.read_bytes()).hexdigest()
    assert p11c_h == "f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c"
    print(f"[OK] {label}: 63/63 frozen WEDA hashes + SisFall P11C hash verified (0 mismatches).")


def main():
    verify_hashes("BEFORE")

    l0 = pd.read_csv(P13B / "L0" / "pooled_oof_predictions.csv").sort_values("window_index").reset_index(drop=True)
    l2 = pd.read_csv(P13B / "L2" / "pooled_oof_predictions.csv").sort_values("window_index").reset_index(drop=True)
    assert (l0["window_index"].values == l2["window_index"].values).all()
    assert len(l0) == 15772

    # 1. Event-level audit (350 fall events = unique trial_id where is_fall_folder==True & true_label==1)
    # Match exact P303 event definition: positive windows (true_label==1) grouped by trial_id
    l0_f = l0[l0["true_label"] == 1].copy()
    l2_f = l2[l2["true_label"] == 1].copy()

    ev0 = l0_f.groupby("trial_id").agg(
        outer_fold=("outer_fold", "first"),
        subject_id=("subject_id", "first"),
        activity=("activity", "first"),
        n_pos_win=("window_index", "count"),
        rec_peak_A=("peak_A", "max"),
        l0_max_prob=("predicted_probability", "max"),
        l0_thr=("thr_val_ev100", "first"),
        l0_det=("pred_val_ev100", "max"),
    ).reset_index()

    ev2 = l2_f.groupby("trial_id").agg(
        l2_max_prob=("predicted_probability", "max"),
        l2_thr=("thr_val_ev100", "first"),
        l2_det=("pred_val_ev100", "max"),
        l2_det_f1=("pred_val_f1_max", "max"),
    ).reset_index()

    ev = ev0.merge(ev2, on="trial_id")
    assert len(ev) == 350, f"Expected 350 fall events, got {len(ev)}"
    n0, n2 = int(ev["l0_det"].sum()), int(ev["l2_det"].sum())
    print(f"[RECONCILED] Event counts at val_ev100: L0={n0}/350, L2={n2}/350")

    missed = ev[(ev["l0_det"] == 0) | (ev["l2_det"] == 0)].copy()
    missed["status"] = np.where((missed["l0_det"] == 1) & (missed["l2_det"] == 0), "L0_DETECTED_L2_MISSED",
                       np.where((missed["l0_det"] == 0) & (missed["l2_det"] == 1), "L0_MISSED_L2_DETECTED", "BOTH_MISSED"))
    missed.to_csv(OUT / "l0_l2_missed_event_audit.csv", index=False)
    print("\n=== MISSED EVENTS AUDIT ===")
    print(missed[["trial_id", "outer_fold", "subject_id", "activity", "rec_peak_A", "l0_max_prob", "l0_thr", "l2_max_prob", "l2_thr", "status"]].to_string(index=False))

    # 2. Reconcile low-energy window-level vs event-level recall
    w_le0 = l0_f[l0_f["peak_A"] < 20.0]
    w_le2 = l2_f[l2_f["peak_A"] < 20.0]
    print(f"\n[WINDOW-LEVEL peak_A < 20] n={len(w_le0)} | L0={int(w_le0['pred_val_ev100'].sum())}/{len(w_le0)} ({w_le0['pred_val_ev100'].mean():.4f}) | L2={int(w_le2['pred_val_ev100'].sum())}/{len(w_le2)} ({w_le2['pred_val_ev100'].mean():.4f})")

    le_rows = []
    for cutoff in [20.0, 30.0]:
        for band, mask in [(f"peak_A < {int(cutoff)}", ev["rec_peak_A"] < cutoff), (f"peak_A >= {int(cutoff)}", ev["rec_peak_A"] >= cutoff)]:
            sub = ev[mask]
            n_tot = len(sub)
            c0, c2 = int(sub["l0_det"].sum()), int(sub["l2_det"].sum())
            le_rows.append({
                "cutoff_ms2": cutoff, "energy_band": band, "fold": "ALL",
                "n_events": n_tot, "l0_detected": c0, "l0_event_recall": round(c0 / n_tot, 4) if n_tot else None,
                "l2_detected": c2, "l2_event_recall": round(c2 / n_tot, 4) if n_tot else None,
                "diff_l2_minus_l0": c2 - c0,
            })
            for fidx in range(1, 6):
                sf = sub[sub["outer_fold"] == fidx]
                nt = len(sf)
                s0, s2 = int(sf["l0_det"].sum()), int(sf["l2_det"].sum())
                le_rows.append({
                    "cutoff_ms2": cutoff, "energy_band": band, "fold": fidx,
                    "n_events": nt, "l0_detected": s0, "l0_event_recall": round(s0 / nt, 4) if nt else None,
                    "l2_detected": s2, "l2_event_recall": round(s2 / nt, 4) if nt else None,
                    "diff_l2_minus_l0": s2 - s0,
                })
    pd.DataFrame(le_rows).to_csv(OUT / "low_energy_event_level_comparison.csv", index=False)
    print("\n=== EVENT-LEVEL LOW-ENERGY COMPARISON (ALL FOLDS) ===")
    print(pd.DataFrame([r for r in le_rows if r["fold"] == "ALL"]).to_string(index=False))

    # 3. Per-fold operating point comparison
    pf = pd.read_csv(P13B / "per_fold_metrics.csv")
    pf0 = pf[(pf["arm"] == "L0") & (pf["policy"] == "val_ev100")].set_index("fold")
    pf2 = pf[(pf["arm"] == "L2") & (pf["policy"] == "val_ev100")].set_index("fold")
    comp_rows = []
    for fidx in range(1, 6):
        comp_rows.append({
            "fold": fidx,
            "l0_thr": pf0.loc[fidx, "threshold"], "l2_thr": pf2.loc[fidx, "threshold"],
            "l0_ev_rec": pf0.loc[fidx, "event_recall"], "l2_ev_rec": pf2.loc[fidx, "event_recall"],
            "delta_ev_rec": round(float(pf2.loc[fidx, "event_recall"] - pf0.loc[fidx, "event_recall"]), 4),
            "l0_ep_hr": pf0.loc[fidx, "pure_adl_ep_hr"], "l2_ep_hr": pf2.loc[fidx, "pure_adl_ep_hr"],
            "delta_ep_hr": round(float(pf2.loc[fidx, "pure_adl_ep_hr"] - pf0.loc[fidx, "pure_adl_ep_hr"]), 2),
            "l0_pr_auc": pf0.loc[fidx, "pr_auc"], "l2_pr_auc": pf2.loc[fidx, "pr_auc"],
            "delta_pr_auc": round(float(pf2.loc[fidx, "pr_auc"] - pf0.loc[fidx, "pr_auc"]), 4),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "per_fold_operating_point_comparison.csv", index=False)

    # 4. Descriptive nearby thresholds for L2 (outer-test descriptive ONLY, never for selection)
    print("\n=== DESCRIPTIVE NEARBY THRESHOLDS (L2, OUTER-TEST DESCRIPTIVE ONLY) ===")
    for shift in [-0.10, -0.05, 0.0, +0.025]:
        det_ev = int((ev["l2_max_prob"] >= (ev["l2_thr"] + shift)).sum())
        adl_fp = int((l2.loc[l2["is_fall_folder"] == False, "predicted_probability"] >= (l2.loc[l2["is_fall_folder"] == False, "thr_val_ev100"] + shift)).sum())
        print(f"  L2 thr {shift:+.3f}: Events={det_ev}/350 ({det_ev/350:.4f}) | Pure-ADL FP windows={adl_fp}")

    # 5. Subject-clustered bootstrap (B=2000) on 25 subjects for ΔEventRecall and ΔPure-ADL FP windows
    rng = np.random.default_rng(42)
    subjs = sorted(l0["subject_id"].unique())
    subj_ev = {}
    for s in subjs:
        es = ev[ev["subject_id"] == s]
        m0 = l0[(l0["subject_id"] == s) & (l0["is_fall_folder"] == False)]
        m2 = l2[(l2["subject_id"] == s) & (l2["is_fall_folder"] == False)]
        subj_ev[s] = (int(es["l0_det"].sum()), int(es["l2_det"].sum()), len(es), int(m0["pred_val_ev100"].sum()), int(m2["pred_val_ev100"].sum()))

    d_rec, d_fp = [], []
    for _ in range(2000):
        samp = rng.choice(subjs, size=len(subjs), replace=True)
        e0 = e2 = et = f0 = f2 = 0
        for s in samp:
            a, b, c, d, e = subj_ev[s]
            e0 += a; e2 += b; et += c; f0 += d; f2 += e
        if et > 0:
            d_rec.append((e2 - e0) / et)
        d_fp.append(f2 - f0)
    print(f"\n[BOOTSTRAP B=2000, 25 subjects] dEventRec 95% CI = [{np.percentile(d_rec, 2.5):.4f}, {np.percentile(d_rec, 97.5):.4f}] | dPureADL_FP_win 95% CI = [{np.percentile(d_fp, 2.5):.1f}, {np.percentile(d_fp, 97.5):.1f}] | P(L2_FP < L0_FP) = {np.mean(np.array(d_fp) < 0):.4f}")

    verify_hashes("AFTER")


if __name__ == "__main__":
    main()
