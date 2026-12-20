"""Phase 3 / Task 1 - Step 2: tabular error analysis (false positives, false negatives, A-vs-C2 error overlap).

Strictly retrospective & read-only: uses cached Phase 2B OOF predictions + signals. No model is loaded or trained.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\Fall_Detection_Latest")
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis"
CACHE, TAB = OUT / "_cache", OUT / "_tables"
TAB.mkdir(exist_ok=True)
FS = 50.0
OPS = {"f1": "val_f1_max (own val-selected thr)", "f2": "val_f2_max (own val-selected thr)", "fix050": "fixed thr=0.50 (both)"}

ACT_NAMES = {
    "D01": "Walking", "D02": "Jogging", "D03": "Walking up/downstairs", "D04": "Sit on chair, wait, get up",
    "D05": "Sit, attempt to get up, collapse into chair", "D06": "Crouch, tie shoes, get up",
    "D07": "Stumble while walking", "D08": "Gentle jump (reach high object)", "D09": "Hit table with hand",
    "D10": "Clapping hands", "D11": "Open/close door", "F01": "Fall fwd walking (slip)",
    "F02": "Lateral fall walking (slip)", "F03": "Fall bwd walking (slip)", "F04": "Fall fwd walking (trip)",
    "F05": "Fall bwd trying to sit", "F06": "Fall fwd sitting (faint)", "F07": "Fall bwd sitting (faint)",
    "F08": "Lateral fall sitting (faint)",
}


# ----------------------------------------------------------------------------- helpers
def fmtv(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmtv(v) for v in r) + " |")
    return "\n".join(lines)


def save_tab(name: str, df: pd.DataFrame):
    (TAB / f"{name}.md").write_text(md(df), encoding="utf-8")


def add_preds(m: pd.DataFrame) -> pd.DataFrame:
    m = m.rename(columns={"predicted_probability": "prob", "true_label": "label"}).copy()
    m["pred_f1"] = m["predicted_class"].astype(int)
    m["pred_f2"] = m["predicted_class_f2"].astype(int)
    m["pred_fix050"] = (m["prob"] >= 0.5).astype(int)
    return m


def find_runs(m: pd.DataFrame, flag: pd.Series) -> pd.DataFrame:
    rows = []
    for tid, g in m.groupby("trial_id", sort=False):
        f = flag.loc[g.index].to_numpy().astype(int)
        if not f.any():
            continue
        d = np.diff(np.concatenate(([0], f, [0])))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            w = g.iloc[s:e]
            adj = bool((s > 0 and g["label"].iloc[s - 1] == 1) or (e < len(g) and g["label"].iloc[e] == 1))
            rows.append(dict(trial_id=tid, subject_id=int(w["subject_id"].iloc[0]), activity=w["activity"].iloc[0],
                             outer_fold=int(w["outer_fold"].iloc[0]), is_fall_folder=bool(w["is_fall_folder"].iloc[0]),
                             start_widx=int(w["widx"].iloc[0]), end_widx=int(w["widx"].iloc[-1]), n_win=int(e - s),
                             t_start=float(w["window_t0"].iloc[0]), t_end=float(w["window_t1"].iloc[-1]),
                             dur_sec=float(w["window_t1"].iloc[-1] - w["window_t0"].iloc[0]),
                             mean_prob=float(w["prob"].mean()), max_prob=float(w["prob"].max()),
                             adjacent_to_fall_interval=adj))
    return pd.DataFrame(rows)


def trial_signal(X, m, tid):
    idx = m.index[m["trial_id"] == tid].to_numpy()
    n = len(idx)
    sig = np.empty((32 * (n - 1) + 128, 8), dtype=np.float32)
    for k, i in enumerate(idx):
        sig[32 * k: 32 * k + 128] = X[i]
    t = float(m.loc[idx[0], "window_t0"]) + np.arange(len(sig)) / FS
    return t, sig


def mn(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


# ----------------------------------------------------------------------------- load
mc = add_preds(pd.read_pickle(CACHE / "master_c2.pkl"))
ma = add_preds(pd.read_pickle(CACHE / "master_a.pkl"))
tr = pd.read_pickle(CACHE / "trials_c2.pkl")
X = np.load(CACHE / "X_c2.npy", mmap_mode="r")
tr["ann_len"] = np.where(tr["is_fall_folder"], tr["fall_end"] - tr["fall_start"], 0.0)
tr["neg_sec"] = tr["duration_sec"] - tr["ann_len"]
tr_idx = tr.set_index("trial_id")
M = {"c2": mc, "a": ma}
stats_out = {}

# ============================================================================= 1. FALSE POSITIVES
def fp_runs(m, op):
    neg_flag = (m["label"] == 0) & (m[f"pred_{op}"] == 1)
    r = find_runs(m, neg_flag)
    return r


RUNS = {(s, op): fp_runs(M[s], op) for s in M for op in OPS}


def activity_table(s, op):
    m = M[s]
    neg = m[m["label"] == 0]
    r = RUNS[(s, op)]
    rows = []
    for act, g in neg.groupby("activity"):
        trials = tr[tr["activity"] == act]
        hrs = trials["neg_sec"].sum() / 3600.0
        fp = g[g[f"pred_{op}"] == 1]
        rr = r[r["activity"] == act]
        rows.append({
            "activity": act, "name": ACT_NAMES[act], "is_fall_folder": act.startswith("F"),
            "n_recordings": g["trial_id"].nunique(), "n_subjects": g["subject_id"].nunique(),
            "neg_hours": hrs, "neg_windows": len(g),
            "fp_windows": len(fp), "fp_rate_pct": 100.0 * len(fp) / len(g),
            "episodes": len(rr), "episodes_per_hr": len(rr) / hrs if hrs > 0 else np.nan,
            "recs_with_fp": fp["trial_id"].nunique(),
            "pct_recs_with_fp": 100.0 * fp["trial_id"].nunique() / g["trial_id"].nunique(),
            "longest_run_win": int(rr["n_win"].max()) if len(rr) else 0,
            "longest_run_sec": float(rr["dur_sec"].max()) if len(rr) else 0.0,
            "mean_run_win": float(rr["n_win"].mean()) if len(rr) else 0.0,
            "isolated_share_pct": 100.0 * float((rr["n_win"] == 1).mean()) if len(rr) else np.nan,
            "mean_fp_prob": float(fp["prob"].mean()) if len(fp) else np.nan,
            "max_fp_prob": float(fp["prob"].max()) if len(fp) else np.nan,
            "fp_prob_ge_0.9": int((fp["prob"] >= 0.9).sum()),
            "neg_prob_mean": float(g["prob"].mean()), "neg_prob_p95": float(g["prob"].quantile(0.95)),
            "neg_prob_max": float(g["prob"].max()), "neg_share_prob_ge_0.5_pct": 100.0 * float((g["prob"] >= 0.5).mean()),
        })
    return pd.DataFrame(rows).set_index("activity")


ACT = {(s, op): activity_table(s, op) for s in M for op in OPS}
base = ACT[("c2", "f1")][["name", "is_fall_folder", "n_recordings", "n_subjects", "neg_hours", "neg_windows"]].copy()
wide = base.copy()
for (s, op), t in ACT.items():
    keep = ["fp_windows", "fp_rate_pct", "episodes", "episodes_per_hr", "recs_with_fp", "pct_recs_with_fp",
            "longest_run_win", "longest_run_sec", "mean_run_win", "isolated_share_pct", "mean_fp_prob", "max_fp_prob",
            "fp_prob_ge_0.9", "neg_prob_mean", "neg_prob_p95", "neg_prob_max", "neg_share_prob_ge_0.5_pct"]
    wide = wide.join(t[keep].add_prefix(f"{s}_{op}_"))
wide.reset_index().to_csv(OUT / "false_positive_activity_summary.csv", index=False)

for op in ("f1", "f2"):
    t = ACT[("c2", op)].join(ACT[("a", op)][["episodes_per_hr", "fp_windows"]].add_prefix("A_"))
    t = t[~t["is_fall_folder"]].reset_index()
    t = t[["activity", "name", "n_recordings", "neg_hours", "fp_windows", "fp_rate_pct", "episodes", "episodes_per_hr",
           "pct_recs_with_fp", "longest_run_win", "longest_run_sec", "isolated_share_pct", "mean_fp_prob", "fp_prob_ge_0.9",
           "neg_prob_p95", "A_fp_windows", "A_episodes_per_hr"]].sort_values("episodes_per_hr", ascending=False)
    save_tab(f"fp_activity_c2_{op}", t)
    fb = ACT[("c2", op)].join(ACT[("a", op)][["episodes_per_hr", "fp_windows"]].add_prefix("A_"))
    fb = fb[fb["is_fall_folder"]].reset_index()[["activity", "name", "n_recordings", "neg_windows", "fp_windows", "fp_rate_pct",
                                                 "episodes", "longest_run_win", "mean_fp_prob", "A_fp_windows"]]
    save_tab(f"fp_fallfolder_negatives_c2_{op}", fb)

# by subject
def subject_table(s, op):
    m, r = M[s], RUNS[(s, op)]
    rows = []
    for sid, g in m.groupby("subject_id"):
        adl = g[~g["is_fall_folder"]]
        fb = g[(g["is_fall_folder"]) & (g["label"] == 0)]
        hrs = tr[(tr["subject_id"] == sid) & (~tr["is_fall_folder"])]["duration_sec"].sum() / 3600.0
        fpa = adl[adl[f"pred_{op}"] == 1]
        rr = r[(r["subject_id"] == sid) & (~r["is_fall_folder"])]
        top = fpa["activity"].value_counts().head(3)
        rows.append({
            "subject_id": sid, "group": "young" if sid <= 14 else "elder", "outer_fold": int(g["outer_fold"].iloc[0]),
            "n_adl_recs": adl["trial_id"].nunique(), "adl_hours": hrs, "adl_windows": len(adl),
            "adl_fp_windows": len(fpa), "adl_fp_rate_pct": 100.0 * len(fpa) / max(len(adl), 1),
            "adl_episodes": len(rr), "adl_episodes_per_hr": len(rr) / hrs if hrs > 0 else np.nan,
            "adl_longest_run_win": int(rr["n_win"].max()) if len(rr) else 0,
            "adl_max_fp_prob": float(fpa["prob"].max()) if len(fpa) else np.nan,
            "fallfolder_neg_windows": len(fb), "fallfolder_fp_windows": int((fb[f"pred_{op}"] == 1).sum()),
            "top_fp_activities": "; ".join(f"{a}:{n}" for a, n in top.items()),
        })
    return pd.DataFrame(rows).set_index("subject_id")


SUBJ = {(s, op): subject_table(s, op) for s in M for op in ("f1", "f2")}
ws = SUBJ[("c2", "f1")].copy()
for (s, op), t in SUBJ.items():
    if (s, op) == ("c2", "f1"):
        continue
    ws = ws.join(t[["adl_fp_windows", "adl_episodes", "adl_episodes_per_hr", "fallfolder_fp_windows"]].add_prefix(f"{s}_{op}_"))
ws.reset_index().to_csv(OUT / "false_positive_subject_summary.csv", index=False)
for op in ("f1", "f2"):
    t = SUBJ[("c2", op)].join(SUBJ[("a", op)][["adl_episodes_per_hr"]].add_prefix("A_")).reset_index()
    save_tab(f"fp_subject_c2_{op}", t.drop(columns=["adl_windows", "fallfolder_neg_windows"]))

# by recording + episodes
rec_rows = []
for tid, g in mc.groupby("trial_id", sort=False):
    r1 = RUNS[("c2", "f1")]; r2 = RUNS[("c2", "f2")]; ra = RUNS[("a", "f1")]
    gneg = g[g["label"] == 0]
    rr = r1[r1["trial_id"] == tid]
    rec_rows.append({
        "trial_id": tid, "subject_id": int(g["subject_id"].iloc[0]), "activity": g["activity"].iloc[0], "outer_fold": int(g["outer_fold"].iloc[0]),
        "is_fall_folder": bool(g["is_fall_folder"].iloc[0]), "n_windows": len(g), "neg_windows": len(gneg),
        "c2_f1_fp_windows": int((gneg["pred_f1"] == 1).sum()), "c2_f1_episodes": len(rr),
        "c2_f1_longest_run_win": int(rr["n_win"].max()) if len(rr) else 0,
        "c2_f2_fp_windows": int((gneg["pred_f2"] == 1).sum()), "c2_f2_episodes": int((r2["trial_id"] == tid).sum()),
        "c2_neg_max_prob": float(gneg["prob"].max()) if len(gneg) else np.nan,
        "a_f1_fp_windows": int(((ma[ma["trial_id"] == tid]["label"] == 0) & (ma[ma["trial_id"] == tid]["pred_f1"] == 1)).sum()),
        "a_f1_episodes": int((ra["trial_id"] == tid).sum()),
    })
REC = pd.DataFrame(rec_rows)
REC.to_csv(OUT / "false_positive_recording_summary.csv", index=False)
top_rec = REC[~REC["is_fall_folder"]].sort_values(["c2_f1_fp_windows", "c2_neg_max_prob"], ascending=False).head(15)
save_tab("fp_top_recordings_c2_f1", top_rec[["trial_id", "activity", "outer_fold", "neg_windows", "c2_f1_fp_windows",
                                              "c2_f1_episodes", "c2_f1_longest_run_win", "c2_neg_max_prob", "a_f1_fp_windows"]])
ep_all = pd.concat([RUNS[("c2", op)].assign(operating_point=op) for op in ("f1", "f2")])
ep_all.to_csv(OUT / "false_positive_episodes_c2.csv", index=False)
n_adl_recs_with_fp = REC[(~REC["is_fall_folder"])]
stats_out["adl_recordings"] = int(len(n_adl_recs_with_fp))
stats_out["adl_recs_with_any_fp_c2_f1"] = int((n_adl_recs_with_fp["c2_f1_fp_windows"] > 0).sum())
stats_out["adl_recs_with_any_fp_c2_f2"] = int((n_adl_recs_with_fp["c2_f2_fp_windows"] > 0).sum())

# concentration: share of FP windows by top activities / subjects (pure ADL)
for op in ("f1", "f2"):
    a = ACT[("c2", op)]; a = a[~a["is_fall_folder"]]
    tot = a["fp_windows"].sum()
    stats_out[f"c2_{op}_pure_adl_fp_windows"] = int(tot)
    stats_out[f"c2_{op}_top4_activity_share_pct"] = float(100 * a["fp_windows"].nlargest(4).sum() / tot)
    stats_out[f"c2_{op}_top4_activities"] = list(a["fp_windows"].nlargest(4).index)
    s_ = SUBJ[("c2", op)]
    stats_out[f"c2_{op}_young_fp_share_pct"] = float(100 * s_[s_["group"] == "young"]["adl_fp_windows"].sum() / s_["adl_fp_windows"].sum())
    hy = tr[(~tr["is_fall_folder"]) & (tr["subject_id"] <= 14)]["duration_sec"].sum() / 3600
    he = tr[(~tr["is_fall_folder"]) & (tr["subject_id"] > 14)]["duration_sec"].sum() / 3600
    ry = s_[s_["group"] == "young"]["adl_episodes"].sum(); re_ = s_[s_["group"] == "elder"]["adl_episodes"].sum()
    stats_out[f"c2_{op}_young_ep_per_hr"] = float(ry / hy); stats_out[f"c2_{op}_elder_ep_per_hr"] = float(re_ / he)
    stats_out["adl_hours_young"], stats_out["adl_hours_elder"] = float(hy), float(he)

# isolated vs continuous
rl_rows = []
for s in M:
    for op in ("f1", "f2"):
        r = RUNS[(s, op)]; r = r[~r["is_fall_folder"]]
        n = len(r)
        fpw = r["n_win"].sum()
        rl_rows.append({"strategy": s.upper(), "op": op, "episodes": n, "fp_windows": int(fpw),
                        "len1": int((r["n_win"] == 1).sum()), "len2": int((r["n_win"] == 2).sum()), "len3": int((r["n_win"] == 3).sum()),
                        "len4": int((r["n_win"] == 4).sum()), "len5+": int((r["n_win"] >= 5).sum()),
                        "isolated_pct_of_episodes": 100 * (r["n_win"] == 1).mean(),
                        "pct_fp_windows_in_runs>=2": 100 * r.loc[r["n_win"] >= 2, "n_win"].sum() / fpw,
                        "median_dur_sec": r["dur_sec"].median(), "max_dur_sec": r["dur_sec"].max()})
save_tab("fp_runlength", pd.DataFrame(rl_rows))

# temporal-confirmation simulation (DESCRIPTIVE ONLY - never used to select anything)
def confirm_sim(s, op, k):
    m = M[s]
    flag = (m[f"pred_{op}"] == 1)
    ep_adl, ep_fb = 0, 0
    det, lat = 0, []
    for tid, g in m.groupby("trial_id", sort=False):
        f = flag.loc[g.index].to_numpy().astype(int)
        if not f.any():
            continue
        d = np.diff(np.concatenate(([0], f, [0])))
        for st, en in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if en - st < k:
                continue
            w = g.iloc[st:en]
            if not bool(w["is_fall_folder"].iloc[0]):
                ep_adl += 1
            elif (w["label"] == 1).sum() == 0:
                ep_fb += 1
    fall_trials = tr[tr["has_annotated_fall_event"]]
    for tid in fall_trials["trial_id"]:
        g = m[m["trial_id"] == tid]
        f = (g[f"pred_{op}"] == 1).to_numpy().astype(int)
        y = g["label"].to_numpy()
        d = np.diff(np.concatenate(([0], f, [0])))
        ok = False
        for st, en in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if en - st >= k and (y[st:en] == 1).any():
                ok = True
                lat.append(float(g["window_t1"].iloc[st + k - 1] - tr_idx.loc[tid, "fall_start"]))
                break
        det += ok
    hrs = tr[~tr["is_fall_folder"]]["duration_sec"].sum() / 3600
    return {"strategy": s.upper(), "op": op, "k_consecutive": k, "pure_adl_episodes": ep_adl,
            "pure_adl_ep_per_hr": ep_adl / hrs, "events_detected": det, "event_recall": det / len(fall_trials),
            "median_latency_sec": float(np.median(lat)) if lat else np.nan}


cs = pd.DataFrame([confirm_sim(s, op, k) for s in M for op in ("f1", "f2") for k in (1, 2, 3, 4)])
cs.to_csv(OUT / "temporal_confirmation_simulation_descriptive.csv", index=False)
save_tab("temporal_confirm", cs)

# FP-vs-TN signal feature comparison (C2 windows)
FEATS = ["peak_A", "min_A", "range_A", "std_A", "mean_A", "peak_G", "mean_G", "std_G", "jerk_max", "peak_pos", "post_peak_std_A", "pre_peak_min_A"]
adl = mc[~mc["is_fall_folder"]]
fall_w = mc[mc["label"] == 1]
fp_w = adl[adl["pred_f1"] == 1]
tn_w = adl[adl["pred_f1"] == 0]
rows = []
for f in FEATS:
    try:
        auc = roc_auc_score(np.r_[np.ones(len(fp_w)), np.zeros(len(tn_w))], np.r_[fp_w[f].fillna(fp_w[f].median()), tn_w[f].fillna(tn_w[f].median())])
    except Exception:
        auc = np.nan
    rows.append({"feature": f, "fall_windows_median": fall_w[f].median(), "ADL_FP_median": fp_w[f].median(),
                 "ADL_TN_median": tn_w[f].median(), "AUC_FP_vs_TN": auc,
                 "pct_FP_above_fall_p25": 100 * float((fp_w[f] > fall_w[f].quantile(0.25)).mean()),
                 "pct_TN_above_fall_p25": 100 * float((tn_w[f] > fall_w[f].quantile(0.25)).mean())})
FC = pd.DataFrame(rows)
FC.to_csv(OUT / "feature_comparison_fp_vs_tn_vs_fall.csv", index=False)
save_tab("adl_feature_compare", FC)
rows = []
for act in ["D05", "D07", "D08", "D09", "D01", "D02", "D03", "D04", "D06", "D10", "D11"]:
    g = adl[adl["activity"] == act]
    for lab, gg in (("FP", g[g["pred_f1"] == 1]), ("TN", g[g["pred_f1"] == 0])):
        if len(gg):
            rows.append({"activity": act, "class": lab, "n": len(gg), "peak_A": gg["peak_A"].median(), "peak_G": gg["peak_G"].median(),
                         "range_A": gg["range_A"].median(), "jerk_max": gg["jerk_max"].median(),
                         "min_A": gg["min_A"].median(), "post_peak_std_A": gg["post_peak_std_A"].median()})
save_tab("adl_feature_by_activity", pd.DataFrame(rows))
pd.DataFrame(rows).to_csv(OUT / "feature_by_activity_fp_vs_tn.csv", index=False)

# ============================================================================= 2. FALSE NEGATIVES
fall_tr = tr[tr["has_annotated_fall_event"]].copy()
rows = []
for tid in fall_tr["trial_id"]:
    t, sig = trial_signal(X, mc, tid)
    A, G = sig[:, 6], sig[:, 7]
    fs, fe = tr_idx.loc[tid, "fall_start"], tr_idx.loc[tid, "fall_end"]
    inn = (t >= fs) & (t <= fe)
    i_pk_all = int(np.argmax(A))
    ia = np.where(inn)[0]
    i_pk = ia[int(np.argmax(A[ia]))]
    t_pk = float(t[i_pk])
    pre = (t >= fs) & (t <= t_pk)
    pos = (t >= t_pk + 0.4) & (t <= t_pk + 1.6)
    base_ = (t >= fs - 2.0) & (t < fs)
    row = {"trial_id": tid, "subject_id": int(tr_idx.loc[tid, "subject_id"]), "fall_code": tr_idx.loc[tid, "activity"],
           "fall_name": ACT_NAMES[tr_idx.loc[tid, "activity"]], "outer_fold": int(mc.loc[mc["trial_id"] == tid, "outer_fold"].iloc[0]),
           "ann_start": fs, "ann_end": fe, "ann_dur_sec": fe - fs, "trial_dur_sec": float(tr_idx.loc[tid, "duration_sec"]),
           "peak_A": float(A[i_pk]), "peak_G": float(G[inn].max()), "peak_time_rel_ann": (t_pk - fs) / (fe - fs), "t_peak": t_pk,
           "overall_trial_peak_inside_ann": bool(fs <= t[i_pk_all] <= fe), "freefall_min_A": float(A[pre].min()),
           "post_impact_std_A": float(A[pos].std()) if pos.sum() >= 10 else np.nan,
           "mean_A_in_ann": float(A[inn].mean()), "mean_G_in_ann": float(G[inn].mean()),
           "prefall_mean_A": float(A[base_].mean()) if base_.sum() >= 10 else np.nan,
           "peak_A_over_prefall": float(A[i_pk] / A[base_].mean()) if base_.sum() >= 10 else np.nan}
    for s in M:
        g = M[s][M[s]["trial_id"] == tid]
        pos_w = g[g["label"] == 1]
        for op in OPS:
            det = pos_w[pos_w[f"pred_{op}"] == 1]
            row[f"{s}_{op}_event_detected"] = int(len(det) > 0)
            row[f"{s}_{op}_window_recall"] = len(det) / max(len(pos_w), 1)
            row[f"{s}_{op}_first_det_latency_sec"] = float(det["window_t1"].iloc[0] - fs) if len(det) else np.nan
        row[f"{s}_n_label1_windows"] = len(pos_w)
        row[f"{s}_max_prob_label1"] = float(pos_w["prob"].max())
        row[f"{s}_mean_prob_label1"] = float(pos_w["prob"].mean())
        row[f"{s}_max_prob_trial"] = float(g["prob"].max())
        row[f"{s}_thr_f1"] = float(g["selected_threshold"].iloc[0])
        # does the best window contain the impact peak?
        row[f"{s}_peak_window_prob"] = float(g.loc[(g["window_t0"] <= t_pk) & (g["window_t1"] >= t_pk), "prob"].max())
    for op in OPS:
        a_, c_ = row[f"a_{op}_event_detected"], row[f"c2_{op}_event_detected"]
        row[f"event_change_{op}"] = {(1, 1): "both_detected", (0, 1): "recovered_by_C2", (1, 0): "lost_by_C2", (0, 0): "both_missed"}[(a_, c_)]
    rows.append(row)
FN = pd.DataFrame(rows)
FN.to_csv(OUT / "false_negative_fall_summary.csv", index=False)
fall_tr_feat = FN.set_index("trial_id")

# event-level tables
def ev_table(by):
    rr = []
    for key, g in FN.groupby(by):
        r = {by: key, "n_events": len(g)}
        for s in ("c2", "a"):
            for op in ("f1", "f2"):
                r[f"{s}_{op}_detected"] = int(g[f"{s}_{op}_event_detected"].sum())
                r[f"{s}_{op}_win_recall"] = float(g[f"{s}_{op}_window_recall"].mean())
        r["peak_A_median"] = g["peak_A"].median()
        r["peak_G_median"] = g["peak_G"].median()
        r["c2_max_prob_label1_median"] = g["c2_max_prob_label1"].median()
        rr.append(r)
    return pd.DataFrame(rr)

save_tab("fn_by_fallcode", ev_table("fall_code"))
save_tab("fn_by_subject", ev_table("subject_id"))
ev_sum = []
for op in OPS:
    ev_sum.append({"op": op, "A_detected": int(FN[f"a_{op}_event_detected"].sum()), "C2_detected": int(FN[f"c2_{op}_event_detected"].sum()),
                   "both": int((FN[f"event_change_{op}"] == "both_detected").sum()), "recovered_by_C2": int((FN[f"event_change_{op}"] == "recovered_by_C2").sum()),
                   "lost_by_C2": int((FN[f"event_change_{op}"] == "lost_by_C2").sum()), "both_missed": int((FN[f"event_change_{op}"] == "both_missed").sum())})
save_tab("ab_events", pd.DataFrame(ev_sum))
miss = FN[(FN["c2_f1_event_detected"] == 0) | (FN["a_f1_event_detected"] == 0)][
    ["trial_id", "fall_code", "outer_fold", "a_f1_event_detected", "c2_f1_event_detected", "a_f2_event_detected", "c2_f2_event_detected",
     "a_max_prob_label1", "c2_max_prob_label1", "a_thr_f1", "c2_thr_f1", "peak_A", "peak_G", "ann_dur_sec", "peak_time_rel_ann"]]
save_tab("fn_missed_events", miss)

# window-level FN breakdown (label-1 windows) with 'contains impact peak' flag
pk = FN.set_index("trial_id")["t_peak"]
w1 = {s: M[s][M[s]["label"] == 1].copy() for s in M}
for s in M:
    w = w1[s]
    w["t_peak"] = w["trial_id"].map(pk)
    w["contains_peak"] = (w["window_t0"] <= w["t_peak"]) & (w["window_t1"] >= w["t_peak"])
    w["ov_bin"] = pd.cut(w["overlap_frac"], [0.0, 0.5, 0.7, 0.9, 1.0001], labels=["0.30-0.50", "0.50-0.70", "0.70-0.90", "0.90-1.00"], include_lowest=True)
    w["pos_bin"] = pd.cut(w["center_rel_ann"], [-1, 0.0, 0.33, 0.66, 1.0, 2], labels=["before_start", "first_third", "mid_third", "last_third", "after_end"])
    w1[s] = w
bd = []
for s in M:
    for op in ("f1", "f2"):
        w = w1[s]
        for grp, col in (("overlap_with_annotation", "ov_bin"), ("position_in_annotated_interval", "pos_bin"), ("window_contains_impact_peak", "contains_peak"), ("fall_code", "activity"), ("subject", "subject_id")):
            for key, g in w.groupby(col, observed=True):
                bd.append({"strategy": s.upper(), "op": op, "group": grp, "bin": str(key), "n_windows": len(g),
                           "fn_windows": int((g[f"pred_{op}"] == 0).sum()), "fn_rate_pct": 100 * float((g[f"pred_{op}"] == 0).mean()),
                           "mean_prob": float(g["prob"].mean())})
BD = pd.DataFrame(bd)
BD.to_csv(OUT / "false_negative_window_breakdown.csv", index=False)
for grp in ("overlap_with_annotation", "position_in_annotated_interval", "window_contains_impact_peak"):
    t = BD[(BD["group"] == grp) & (BD["op"] == "f1")].pivot(index="bin", columns="strategy", values=["n_windows", "fn_rate_pct"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    save_tab(f"fn_window_{grp}", t.reset_index())

# correlation: per-trial window recall (C2 f1) vs features; weak vs strong
cols = ["peak_A", "peak_G", "ann_dur_sec", "peak_time_rel_ann", "freefall_min_A", "post_impact_std_A", "mean_A_in_ann", "mean_G_in_ann", "peak_A_over_prefall"]
rows = []
weak = FN[FN["c2_f1_window_recall"] < 0.6]
strong = FN[FN["c2_f1_window_recall"] >= 0.9]
for c in cols:
    ok = FN[[c, "c2_f1_window_recall"]].dropna()
    rho, p = stats.spearmanr(ok[c], ok["c2_f1_window_recall"])
    rows.append({"feature": c, "spearman_rho_vs_c2_f1_window_recall": rho, "p": p, f"weak(n={len(weak)}) median": weak[c].median(),
                 f"strong(n={len(strong)}) median": strong[c].median(), "MWU_p": mn(weak[c], strong[c])})
save_tab("fall_feature_vs_detection", pd.DataFrame(rows))
pd.DataFrame(rows).to_csv(OUT / "fall_feature_vs_detection.csv", index=False)
stats_out["n_weak_trials_c2_f1(<0.6 window recall)"] = int(len(weak)); stats_out["n_strong_trials_c2_f1(>=0.9)"] = int(len(strong))

# ============================================================================= 3. A vs C2 (window / episode / event)
key = ["trial_id", "widx"]
P = mc[key + ["window_index", "subject_id", "activity", "outer_fold", "is_fall_folder", "window_t0", "window_t1", "label", "prob",
              "pred_f1", "pred_f2", "pred_fix050", "peak_A", "peak_G", "range_A", "group", "overlap_frac"]].merge(
    ma[key + ["window_t0", "window_t1", "label", "prob", "pred_f1", "pred_f2", "pred_fix050"]],
    on=key, suffixes=("_c2", "_a"))
assert len(P) == len(mc)
stats_out["label_mismatch_windows_A_vs_C2"] = int((P["label_c2"] != P["label_a"]).sum())
P["label_consistent"] = P["label_c2"] == P["label_a"]
cats = {}
for op in OPS:
    a, c, y = P[f"pred_{op}_a"], P[f"pred_{op}_c2"], P["label_c2"]
    cat = np.select(
        [(y == 0) & (a == 1) & (c == 1), (y == 0) & (a == 1) & (c == 0), (y == 0) & (a == 0) & (c == 1), (y == 0),
         (y == 1) & (a == 1) & (c == 1), (y == 1) & (a == 0) & (c == 1), (y == 1) & (a == 1) & (c == 0), (y == 1) & (a == 0) & (c == 0)],
        ["FP_shared", "FP_corrected_by_C2", "FP_new_in_C2", "TN_both", "TP_both", "FN_recovered_by_C2", "FN_new_lost_by_C2", "FN_shared"], default="?")
    P[f"cat_{op}"] = cat
    cats[op] = pd.Series(cat).value_counts()
catdf = pd.DataFrame(cats).fillna(0).astype(int).reset_index().rename(columns={"index": "category"})
save_tab("ab_window_cats", catdf)
catdf.to_csv(OUT / "shared_and_corrected_errors_window_category_counts.csv", index=False)
err_mask = np.zeros(len(P), bool)
for op in OPS:
    err_mask |= ~P[f"cat_{op}"].isin(["TN_both", "TP_both"])
P_err = P[err_mask].merge(mc[["window_index", "activity_name", "ann_start", "ann_end"]], on="window_index")
P_err.drop(columns=["label_a"]).rename(columns={"label_c2": "label"}).to_csv(OUT / "shared_and_corrected_errors.csv", index=False)

# by activity: pure-ADL FP categories
for op in ("f1", "f2", "fix050"):
    t = P[(~P["is_fall_folder"])].pivot_table(index="activity", columns=f"cat_{op}", values="window_index", aggfunc="count", fill_value=0)
    for c in ("FP_shared", "FP_corrected_by_C2", "FP_new_in_C2"):
        if c not in t:
            t[c] = 0
    t = t[["FP_shared", "FP_corrected_by_C2", "FP_new_in_C2"]]
    t["A_FP_total"] = t["FP_shared"] + t["FP_corrected_by_C2"]; t["C2_FP_total"] = t["FP_shared"] + t["FP_new_in_C2"]
    t["net_change"] = t["C2_FP_total"] - t["A_FP_total"]
    t = t.reset_index()
    t["name"] = t["activity"].map(ACT_NAMES)
    t.to_csv(OUT / f"ab_fp_by_activity_{op}.csv", index=False)
    save_tab(f"ab_fp_by_activity_{op}", t[["activity", "name", "FP_shared", "FP_corrected_by_C2", "FP_new_in_C2", "A_FP_total", "C2_FP_total", "net_change"]])

# which windows are shared / corrected / new (feature & prob profile)
rows = []
for op in ("f1", "fix050"):
    for c in ("FP_shared", "FP_corrected_by_C2", "FP_new_in_C2", "TN_both"):
        g = P[(P[f"cat_{op}"] == c) & (~P["is_fall_folder"])]
        rows.append({"op": op, "category": c, "n": len(g), "prob_A_median": g["prob_a"].median(), "prob_C2_median": g["prob_c2"].median(),
                     "peak_A_median": g["peak_A"].median(), "peak_G_median": g["peak_G"].median(), "range_A_median": g["range_A"].median(),
                     "young_share_pct": 100 * float((g["group"] == "young").mean()) if len(g) else np.nan})
save_tab("ab_fp_profile", pd.DataFrame(rows))

# episode-level (pure ADL) overlap, own thresholds (f1) and fixed 0.5
rows = []
for op in ("f1", "f2", "fix050"):
    ra = find_runs(ma, (ma["label"] == 0) & (ma[f"pred_{op}"] == 1)); ra = ra[~ra["is_fall_folder"]]
    rc = find_runs(mc, (mc["label"] == 0) & (mc[f"pred_{op}"] == 1)); rc = rc[~rc["is_fall_folder"]]
    def overlaps(x, other):
        o = other[other["trial_id"] == x["trial_id"]]
        return bool(((o["start_widx"] <= x["end_widx"]) & (o["end_widx"] >= x["start_widx"])).any())
    a_shared = ra.apply(lambda x: overlaps(x, rc), axis=1) if len(ra) else pd.Series(dtype=bool)
    c_shared = rc.apply(lambda x: overlaps(x, ra), axis=1) if len(rc) else pd.Series(dtype=bool)
    rows.append({"op": op, "A_episodes": len(ra), "C2_episodes": len(rc), "shared": int(a_shared.sum()),
                 "corrected_by_C2 (A-only)": int((~a_shared).sum()), "new_in_C2 (C2-only)": int((~c_shared).sum()),
                 "A_ep_per_hr": len(ra) / stats_out["adl_hours_young"] if False else len(ra) / ((stats_out["adl_hours_young"] + stats_out["adl_hours_elder"])),
                 "C2_ep_per_hr": len(rc) / ((stats_out["adl_hours_young"] + stats_out["adl_hours_elder"]))})
save_tab("ab_episodes", pd.DataFrame(rows))

# per-event paired table already in FN; recovered/lost listing
lr = FN[(FN["event_change_f1"].isin(["recovered_by_C2", "lost_by_C2"])) | (FN["event_change_f2"].isin(["recovered_by_C2", "lost_by_C2"])) |
        (FN["event_change_fix050"].isin(["recovered_by_C2", "lost_by_C2", "both_missed"]))]
save_tab("ab_event_changes", lr[["trial_id", "fall_code", "event_change_f1", "event_change_f2", "event_change_fix050",
                                  "a_max_prob_label1", "c2_max_prob_label1", "peak_A", "peak_G"]])

# per-fall-code window-level changes
t = P[P["label_c2"] == 1].pivot_table(index="activity", columns="cat_f1", values="window_index", aggfunc="count", fill_value=0).reset_index()
save_tab("ab_fn_by_fallcode_f1", t)

json.dump(stats_out, open(OUT / "error_analysis_stats.json", "w"), indent=1, default=float)
print(json.dumps(stats_out, indent=1, default=float))
print("[step2 done] tables ->", TAB)
