"""Phase 3 / Task 1 - Step 3: summary figures + representative signal-level case studies (retrospective, read-only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\Fall_Detection_Latest")
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis"
CACHE = OUT / "_cache"
VIZ = OUT / "error_analysis_visualizations"
(VIZ / "cases").mkdir(parents=True, exist_ok=True)
FS = 50.0
ACT_NAMES = {
    "D01": "Walking", "D02": "Jogging", "D03": "Walking up/downstairs", "D04": "Sit on chair, wait, get up",
    "D05": "Sit, attempt to get up, collapse into chair", "D06": "Crouch, tie shoes, get up", "D07": "Stumble while walking",
    "D08": "Gentle jump (reach high object)", "D09": "Hit table with hand", "D10": "Clapping hands", "D11": "Open/close door",
    "F01": "Fall fwd walking (slip)", "F02": "Lateral fall walking (slip)", "F03": "Fall bwd walking (slip)",
    "F04": "Fall fwd walking (trip)", "F05": "Fall bwd trying to sit", "F06": "Fall fwd sitting (faint)",
    "F07": "Fall bwd sitting (faint)", "F08": "Lateral fall sitting (faint)",
}


def add_preds(m):
    m = m.rename(columns={"predicted_probability": "prob", "true_label": "label"}).copy()
    m["pred_f1"] = m["predicted_class"].astype(int)
    m["pred_f2"] = m["predicted_class_f2"].astype(int)
    m["pred_fix050"] = (m["prob"] >= 0.5).astype(int)
    return m


mc = add_preds(pd.read_pickle(CACHE / "master_c2.pkl"))
ma = add_preds(pd.read_pickle(CACHE / "master_a.pkl"))
tr = pd.read_pickle(CACHE / "trials_c2.pkl").set_index("trial_id")
X = np.load(CACHE / "X_c2.npy", mmap_mode="r")
FN = pd.read_csv(OUT / "false_negative_fall_summary.csv")
EP = pd.read_csv(OUT / "false_positive_episodes_c2.csv")
ACTW = pd.read_csv(OUT / "false_positive_activity_summary.csv").set_index("activity")
BD = pd.read_csv(OUT / "false_negative_window_breakdown.csv")
CS = pd.read_csv(OUT / "temporal_confirmation_simulation_descriptive.csv")
SUBJ = pd.read_csv(OUT / "false_positive_subject_summary.csv")
P_cnt = {op: pd.read_csv(OUT / f"ab_fp_by_activity_{op}.csv").set_index("activity") for op in ("f1", "f2", "fix050")}
adl_acts = [f"D{i:02d}" for i in range(1, 12)]


def trial_signal(m, tid):
    idx = m.index[m["trial_id"] == tid].to_numpy()
    n = len(idx)
    sig = np.empty((32 * (n - 1) + 128, 8), dtype=np.float32)
    for k, i in enumerate(idx):
        sig[32 * k: 32 * k + 128] = X[i]
    return float(m.loc[idx[0], "window_t0"]) + np.arange(len(sig)) / FS, sig


# ============================================================================ SUMMARY FIGURES
# 1. FP episodes / hour per ADL activity (C2 vs A) at both operating points
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=False)
for ax, op in zip(axs, ("f1", "f2")):
    c = ACTW.loc[adl_acts, f"c2_{op}_episodes_per_hr"]; a = ACTW.loc[adl_acts, f"a_{op}_episodes_per_hr"]
    x = np.arange(len(adl_acts)); ax.bar(x - 0.2, a, 0.4, label="Strategy A", color="#9aa5b1"); ax.bar(x + 0.2, c, 0.4, label="Strategy C2", color="#d1495b")
    ax.set_xticks(x); ax.set_xticklabels(adl_acts); ax.set_ylabel("FP episodes per hour of that ADL"); ax.legend()
    ax.set_title(f"Pure-ADL false-alarm episodes/hour by activity ({'val_f1_max' if op=='f1' else 'val_f2_max'})")
    for xi, v in zip(x + 0.2, c):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=7)
plt.tight_layout(); plt.savefig(VIZ / "01_fp_episodes_per_hour_by_activity.png", dpi=120); plt.close()

# 2. episode length distribution
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, op in zip(axs, ("f1", "f2")):
    e = EP[(EP["operating_point"] == op) & (~EP["is_fall_folder"])]
    top = ["D08", "D05", "D07", "D09"]
    bins = np.arange(1, 9) - 0.5
    data = [e[e["activity"] == a]["n_win"] for a in top] + [e[~e["activity"].isin(top)]["n_win"]]
    ax.hist(data, bins=bins, stacked=True, label=top + ["other ADLs"], color=["#d1495b", "#edae49", "#00798c", "#30638e", "#bdbdbd"])
    ax.set_xlabel("consecutive FP windows in an episode (1 = isolated 2.56 s window; k windows = 2.56+0.64(k-1) s)")
    ax.set_ylabel("number of episodes"); ax.set_title(f"C2 pure-ADL FP episode length ({op})"); ax.legend()
plt.tight_layout(); plt.savefig(VIZ / "02_fp_episode_length_distribution.png", dpi=120); plt.close()

# 3. probability distribution of negative windows per ADL activity (C2)
fig, ax = plt.subplots(figsize=(13, 4.6))
neg = mc[(mc["label"] == 0) & (~mc["is_fall_folder"])]
data = [neg[neg["activity"] == a]["prob"].to_numpy() for a in adl_acts]
ax.boxplot(data, tick_labels=adl_acts, showfliers=True, flierprops=dict(markersize=2, alpha=0.4), whis=(5, 95))
ax.axhline(0.5, color="k", ls=":", lw=0.8)
for i, a in enumerate(adl_acts):
    ax.text(i + 1, 1.02, f"{100*(data[i]>=0.5).mean():.1f}%", ha="center", fontsize=8)
ax.set_ylim(-0.02, 1.08); ax.set_ylabel("C2 predicted fall probability"); ax.set_title("C2 outer-test probability of ADL windows by activity (whiskers 5-95%; top: % windows with p>=0.5)")
plt.tight_layout(); plt.savefig(VIZ / "03_adl_probability_by_activity.png", dpi=120); plt.close()

# 4. heatmap subject x activity FP windows (C2 f1)
fpw = mc[(mc["label"] == 0) & (~mc["is_fall_folder"]) & (mc["pred_f1"] == 1)]
hm = fpw.pivot_table(index="subject_id", columns="activity", values="window_index", aggfunc="count", fill_value=0).reindex(columns=adl_acts, fill_value=0)
nwin = mc[(mc["label"] == 0) & (~mc["is_fall_folder"])].pivot_table(index="subject_id", columns="activity", values="window_index", aggfunc="count").reindex(columns=adl_acts)
hm = hm.reindex(sorted(mc["subject_id"].unique()), fill_value=0)
nwin = nwin.reindex(hm.index)
rate = 100 * hm / nwin
fig, ax = plt.subplots(figsize=(11, 8))
im = ax.imshow(rate.to_numpy(dtype=float), cmap="Reds", aspect="auto", vmin=0, vmax=60)
ax.set_xticks(range(len(adl_acts))); ax.set_xticklabels(adl_acts); ax.set_yticks(range(len(hm.index))); ax.set_yticklabels([f"U{s:02d}" for s in hm.index])
for i in range(rate.shape[0]):
    for j in range(rate.shape[1]):
        if not np.isnan(rate.iloc[i, j]):
            ax.text(j, i, f"{int(hm.iloc[i, j])}", ha="center", va="center", fontsize=7, color="k")
ax.set_title("C2 FP windows (val_f1_max) per subject x ADL activity; colour = FP rate % (blank = activity not performed)")
plt.colorbar(im, label="FP rate % of windows"); plt.tight_layout(); plt.savefig(VIZ / "04_fp_heatmap_subject_activity.png", dpi=120); plt.close()

# 5. feature scatter
rng = np.random.default_rng(0)
adl = mc[~mc["is_fall_folder"]]; tn = adl[adl["pred_f1"] == 0]; fp = adl[adl["pred_f1"] == 1]; fw = mc[mc["label"] == 1]
tn_s = tn.iloc[rng.choice(len(tn), 3000, replace=False)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, (fx, fy, xl, yl) in zip(axs, (("peak_A", "peak_G", "window peak |A| (m/s²)", "window peak |G| (rad/s)"), ("range_A", "jerk_max", "window |A| range (m/s²)", "max |d|A|/dt| (m/s³)"))):
    ax.scatter(tn_s[fx], tn_s[fy], s=4, c="#bdbdbd", label="ADL true-negative (3000 sampled)")
    ax.scatter(fw[fx], fw[fy], s=5, c="#30638e", alpha=0.35, label="fall windows (label=1)")
    ax.scatter(fp[fx], fp[fy], s=9, c="#d1495b", label="ADL false positive (C2 f1)")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(markerscale=2, fontsize=8)
axs[0].set_title("Where false positives sit relative to falls & true-negative ADLs"); plt.tight_layout(); plt.savefig(VIZ / "05_feature_scatter_fp_vs_fall.png", dpi=120); plt.close()

# 6. FN structure
fig, axs = plt.subplots(2, 3, figsize=(16, 8))
for r, op in enumerate(("f1", "f2")):
    for c, grp in enumerate(("overlap_with_annotation", "position_in_annotated_interval", "window_contains_impact_peak")):
        b = BD[(BD["group"] == grp) & (BD["op"] == op)]
        bins = list(dict.fromkeys(b["bin"]))
        x = np.arange(len(bins))
        for k, (s, col) in enumerate((("A", "#9aa5b1"), ("C2", "#d1495b"))):
            v = [float(b[(b["strategy"] == s) & (b["bin"] == bn)]["fn_rate_pct"].iloc[0]) for bn in bins]
            axs[r, c].bar(x + (k - 0.5) * 0.4, v, 0.4, color=col, label=s)
        nn = [int(b[(b["strategy"] == "C2") & (b["bin"] == bn)]["n_windows"].iloc[0]) for bn in bins]
        axs[r, c].set_xticks(x); axs[r, c].set_xticklabels([f"{bn}\n(n={n})" for bn, n in zip(bins, nn)], fontsize=8)
        axs[r, c].set_ylabel("false-negative rate of label-1 windows (%)"); axs[r, c].set_title(f"{grp.replace('_', ' ')} ({op})"); axs[r, c].legend()
plt.tight_layout(); plt.savefig(VIZ / "06_false_negative_window_structure.png", dpi=120); plt.close()

# 7. per-trial window recall + features
FN["strength"] = pd.cut(FN["c2_f1_window_recall"], [-0.01, 0.6, 0.9, 1.01], labels=["weak (<0.6)", "partial (0.6-0.9)", "strong (>=0.9)"])
fig, axs = plt.subplots(1, 5, figsize=(18, 4))
axs[0].hist(FN["c2_f1_window_recall"], bins=np.linspace(0, 1, 11), color="#d1495b", alpha=0.8, label="C2"); axs[0].hist(FN["a_f1_window_recall"], bins=np.linspace(0, 1, 11), histtype="step", color="k", label="A")
axs[0].set_xlabel("fraction of label-1 windows detected (per fall recording)"); axs[0].set_ylabel("recordings"); axs[0].legend(); axs[0].set_title("per-recording window recall (f1)")
for ax, col, t in zip(axs[1:], ("peak_A", "peak_G", "freefall_min_A", "post_impact_std_A"), ("impact peak |A| (m/s²)", "peak |G| (rad/s)", "min |A| before impact", "post-impact |A| std (0.4-1.6 s)")):
    groups = [FN[FN["strength"] == s][col].dropna() for s in FN["strength"].cat.categories]
    ax.boxplot(groups, tick_labels=[f"{s.split(' ')[0]}\n(n={len(g)})" for s, g in zip(FN["strength"].cat.categories, groups)], whis=(5, 95)); ax.set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(VIZ / "07_fall_recording_detection_vs_features.png", dpi=120); plt.close()

# 8. A vs C2 error overlap per ADL activity
fig, axs = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for ax, op, ttl in zip(axs, ("f1", "f2", "fix050"), ("own val_f1_max thr", "own val_f2_max thr", "fixed thr=0.50")):
    d = P_cnt[op].reindex(adl_acts).fillna(0)
    x = np.arange(len(adl_acts))
    ax.bar(x, d["FP_shared"], color="#6b6b6b", label="FP in both A & C2")
    ax.bar(x, d["FP_corrected_by_C2"], bottom=d["FP_shared"], color="#2a9d8f", label="FP only in A (corrected by C2)")
    ax.bar(x, d["FP_new_in_C2"], bottom=d["FP_shared"] + d["FP_corrected_by_C2"], color="#e76f51", label="FP only in C2 (new)")
    ax.set_xticks(x); ax.set_xticklabels(adl_acts); ax.set_title(ttl); ax.set_ylabel("ADL false-positive windows")
axs[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(VIZ / "08_ab_false_positive_overlap_by_activity.png", dpi=120); plt.close()

# 9. temporal confirmation (descriptive)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for (s, op), g in CS.groupby(["strategy", "op"]):
    axs[0].plot(g["k_consecutive"], g["pure_adl_ep_per_hr"], marker="o", label=f"{s} {op}")
    axs[1].plot(g["k_consecutive"], 100 * g["event_recall"], marker="o", label=f"{s} {op}")
axs[0].set_xlabel("k consecutive positive windows required"); axs[0].set_ylabel("pure-ADL FP episodes / hour"); axs[0].set_title("Descriptive effect of k-window confirmation (outer test)")
axs[1].set_xlabel("k consecutive positive windows required"); axs[1].set_ylabel("event recall (%)"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(VIZ / "09_temporal_confirmation_descriptive.png", dpi=120); plt.close()

# ============================================================================ CASE STUDIES
cases = []


def pick_detected():
    out = []
    s = FN[(FN["c2_f1_window_recall"] >= 0.9) & (FN["subject_id"] != 14)]
    for label, codes in (("walking-type fall (F01-F04)", ["F01", "F02", "F03", "F04"]), ("sitting-type fall (F05-F08)", ["F05", "F06", "F07", "F08"])):
        g = s[s["fall_code"].isin(codes)]
        med = g["peak_A"].median()
        r = g.iloc[(g["peak_A"] - med).abs().argsort()[:1]].iloc[0]
        out.append((r["trial_id"], f"Detected fall - {label}", "fall recording with window recall>=0.9 whose impact |A| is closest to the group median (typical, not best-case)"))
    g = FN[(FN["subject_id"] == 14) & (FN["c2_f1_window_recall"] >= 0.9)]
    med = g["peak_A"].median()
    r = g.iloc[(g["peak_A"] - med).abs().argsort()[:1]].iloc[0]
    out.append((r["trial_id"], "Detected fall - U14 (50 Hz fall subject)", "U14 recording with window recall>=0.9 closest to the U14 median impact |A|"))
    return out


def pick_missed():
    out = []
    for _, r in FN[FN["c2_f1_event_detected"] == 0].iterrows():
        out.append((r["trial_id"], "Missed fall - C2 val_f1_max event miss", "every C2 event-level miss at val_f1_max"))
    rec = FN[(FN["a_f1_event_detected"] == 0) & (FN["c2_f1_event_detected"] == 1)].sort_values("a_max_prob_label1")
    if len(rec):
        out.append((rec.iloc[0]["trial_id"], "Missed by A, recovered by C2", "A event miss that C2 detects (lowest A max prob among them)"))
    detected = FN[FN["c2_f1_event_detected"] == 1].sort_values("c2_f1_window_recall")
    out.append((detected.iloc[0]["trial_id"], "Weakly detected fall (lowest C2 window recall among detected)", "detected event with the lowest fraction of label-1 windows detected"))
    return out


def pick_fp():
    out = []
    e = EP[(EP["operating_point"] == "f1") & (~EP["is_fall_folder"])]
    for a in ("D08", "D05", "D07", "D09"):
        g = e[e["activity"] == a].sort_values(["n_win", "mean_prob"], ascending=False)
        if len(g):
            r = g.iloc[0]
            out.append((r["trial_id"], f"False positive - {a} {ACT_NAMES[a]}", f"longest (then highest-confidence) C2 f1 FP episode of {a}", (r["t_start"], r["t_end"])))
    other = e[~e["activity"].isin(["D08", "D05", "D07", "D09"])].groupby("activity").size().sort_values(ascending=False)
    if len(other):
        a = other.index[0]
        r = e[e["activity"] == a].sort_values(["n_win", "mean_prob"], ascending=False).iloc[0]
        out.append((r["trial_id"], f"False positive - {a} {ACT_NAMES[a]}", f"longest C2 f1 FP episode of the most FP-prone ADL outside D05/D07/D08/D09", (r["t_start"], r["t_end"])))
    return out


def pick_rejected():
    out = []
    adlw = mc[~mc["is_fall_folder"]]
    for a in ("D08", "D05", "D07", "D09"):
        g = adlw[adlw["activity"] == a].groupby("trial_id").agg(fp=("pred_f1", "sum"), fp2=("pred_f2", "sum"), pk=("peak_A", "max"), mp=("prob", "max"))
        clean = g[(g["fp"] == 0) & (g["fp2"] == 0)]
        if len(clean) == 0:
            clean = g.sort_values("mp").head(3)
        r = clean.sort_values("pk", ascending=False).iloc[0]
        out.append((r.name, f"Correctly rejected - {a} {ACT_NAMES[a]}", f"{a} recording with no C2 FP at either operating point and the highest peak |A| (hard-looking but rejected)"))
    return out


def plot_case(cid, tid, category, rule, span=None):
    t, sig = trial_signal(mc, tid)
    gc = mc[mc["trial_id"] == tid]; ga = ma[ma["trial_id"] == tid]
    fig, axs = plt.subplots(5, 1, figsize=(13, 11), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.2, 0.9, 0.9, 1.5]})
    for i, (c, n) in enumerate(zip("rgb", "xyz")):
        axs[0].plot(t, sig[:, i], lw=0.8, color=c, label=f"acc {n}"); axs[1].plot(t, sig[:, 3 + i], lw=0.8, color=c, label=f"gyro {n}")
    axs[2].plot(t, sig[:, 6], color="k", lw=0.9); axs[2].axhline(9.81, color="grey", ls=":", lw=0.7)
    axs[3].plot(t, sig[:, 7], color="purple", lw=0.9)
    axs[0].set_ylabel("accel (m/s²)"); axs[1].set_ylabel("gyro (rad/s)"); axs[2].set_ylabel("|A| (m/s²)"); axs[3].set_ylabel("|G| (rad/s)")
    axs[0].legend(ncol=3, fontsize=7, loc="upper right"); axs[1].legend(ncol=3, fontsize=7, loc="upper right")
    # probabilities
    for g, col, ls, nm, thr in ((gc, "#d1495b", "-", "C2", float(gc["selected_threshold"].iloc[0])), (ga, "#30638e", "--", "A", float(ga["selected_threshold"].iloc[0]))):
        ctr = 0.5 * (g["window_t0"] + g["window_t1"])
        axs[4].plot(ctr, g["prob"], color=col, ls=ls, marker="o", ms=3, lw=1, label=f"{nm} P(fall)  (val_f1 thr={thr:.2f})")
        axs[4].axhline(thr, color=col, ls=":", lw=0.8)
        pos = g[g["pred_f1"] == 1]
        yb = -0.06 if nm == "C2" else -0.20
        for _, w in pos.iterrows():
            axs[4].hlines(yb - 0.025 * (int(w["widx"]) % 4), w["window_t0"], w["window_t1"], colors=col, lw=3)
    axs[4].set_ylim(-0.38, 1.05); axs[4].set_ylabel("P(fall) / predicted windows"); axs[4].set_xlabel("time (s)"); axs[4].legend(fontsize=8, loc="upper right")
    has_ann = bool(tr.loc[tid, "has_annotated_fall_event"])
    for ax in axs:
        if has_ann:
            ax.axvspan(tr.loc[tid, "fall_start"], tr.loc[tid, "fall_end"], color="#2a9d8f", alpha=0.15)
        if span is not None:
            ax.axvspan(span[0], span[1], color="#d1495b", alpha=0.12)
    if has_ann:
        ia = np.where((t >= tr.loc[tid, "fall_start"]) & (t <= tr.loc[tid, "fall_end"]))[0]
        tp = t[ia[np.argmax(sig[ia, 6])]]
        for ax in axs[:4]:
            ax.axvline(tp, color="#2a9d8f", lw=0.8, ls="--")
    title = f"[{cid}] {category} | {tid} ({ACT_NAMES[tr.loc[tid, 'activity']]}) | subj U{int(tr.loc[tid, 'subject_id']):02d} | outer fold {int(gc['outer_fold'].iloc[0])}"
    sub = ("green band = annotated fall interval; red band = C2 FP episode; bars under P(fall) = predicted-positive windows at val_f1_max "
           "(red C2, blue A)")
    axs[0].set_title(title + "\n" + sub, fontsize=9)
    plt.tight_layout()
    fn = f"{cid}.png"
    plt.savefig(VIZ / "cases" / fn, dpi=105); plt.close()
    pos_c = int(((gc["pred_f1"] == 1)).sum()); pos_a = int(((ga["pred_f1"] == 1)).sum())
    cases.append({"case_id": cid, "category": category, "trial_id": tid, "subject_id": int(tr.loc[tid, "subject_id"]),
                  "activity": tr.loc[tid, "activity"], "activity_name": ACT_NAMES[tr.loc[tid, "activity"]], "outer_fold": int(gc["outer_fold"].iloc[0]),
                  "selection_rule": rule, "c2_max_prob": float(gc["prob"].max()), "a_max_prob": float(ga["prob"].max()),
                  "c2_pred_pos_windows_f1": pos_c, "a_pred_pos_windows_f1": pos_a, "c2_thr_f1": float(gc["selected_threshold"].iloc[0]),
                  "a_thr_f1": float(ga["selected_threshold"].iloc[0]), "peak_A_in_trial": float(sig[:, 6].max()), "peak_G_in_trial": float(sig[:, 7].max()),
                  "fp_episode_t_start": span[0] if span else np.nan, "fp_episode_t_end": span[1] if span else np.nan,
                  "figure": f"error_analysis_visualizations/cases/{fn}"})


n = {"DET": 0, "MIS": 0, "FP": 0, "REJ": 0}
for item in pick_detected():
    n["DET"] += 1; plot_case(f"DET{n['DET']}", item[0], item[1], item[2])
for item in pick_missed():
    n["MIS"] += 1; plot_case(f"MIS{n['MIS']}", item[0], item[1], item[2])
for item in pick_fp():
    n["FP"] += 1; plot_case(f"FP{n['FP']}", item[0], item[1], item[2], span=item[3])
for item in pick_rejected():
    n["REJ"] += 1; plot_case(f"REJ{n['REJ']}", item[0], item[1], item[2])
pd.DataFrame(cases).to_csv(OUT / "representative_error_cases.csv", index=False)
print(pd.DataFrame(cases)[["case_id", "category", "trial_id", "c2_max_prob", "a_max_prob", "c2_pred_pos_windows_f1", "a_pred_pos_windows_f1"]].to_string())
print("[step3 done]", sorted(p.name for p in VIZ.glob("*.png")))
