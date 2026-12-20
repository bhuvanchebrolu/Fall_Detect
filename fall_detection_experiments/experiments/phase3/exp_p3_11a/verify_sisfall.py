"""EXP-P3-11A: Extract SisFall_dataset.zip on D: and run full 4,505-file integrity verification."""
from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Fall_Detection_Latest")
ZIP_PATH = ROOT / "data" / "sisfall" / "SisFall_dataset.zip"
EXT_DIR = ROOT / "data" / "sisfall" / "extracted"
OUT = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "exp_p3_11a"
FROZEN_HASHES = ROOT / "fall_detection_experiments" / "experiments" / "phase3" / "error_analysis" / "frozen_artifact_hashes_before.json"
OUT.mkdir(parents=True, exist_ok=True)

TRIAL_RE = re.compile(r"^([DF]\d{2})_(S[AE]\d{2})_(R\d{2})\.txt$", re.IGNORECASE)
G_SI = 9.80665
ADXL_SCALE = (2.0 * 16.0 / (2**13)) * G_SI        # m/s^2 per LSB (13-bit ±16g)
ITG_SCALE = (2.0 * 2000.0 / (2**16)) * (np.pi / 180.0)  # rad/s per LSB (16-bit ±2000 deg/s)
MMA_SCALE = (2.0 * 8.0 / (2**14)) * G_SI         # m/s^2 per LSB (14-bit ±8g)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    t0 = time.perf_counter()
    # 1. Verify archive integrity + SHA-256
    zip_sha = sha256_file(ZIP_PATH)
    zip_mb = round(ZIP_PATH.stat().st_size / 1e6, 2)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"Corrupt ZIP member: {bad_member}"
        n_members = len(zf.namelist())
        if not EXT_DIR.exists() or len(list(EXT_DIR.rglob("*.txt"))) < 4000:
            zf.extractall(EXT_DIR)
    print(f"[zip] OK | size={zip_mb} MB | members={n_members} | SHA256={zip_sha[:16]}... | corrupt=None")

    # 2. Locate all .txt files (exclude Readme.txt)
    all_txts = sorted(EXT_DIR.rglob("*.txt"))
    readme_files = [p for p in all_txts if "readme" in p.name.lower()]
    trial_files = [p for p in all_txts if "readme" not in p.name.lower()]
    print(f"[files] total .txt={len(all_txts)} | readme={len(readme_files)} | trial_files={len(trial_files)}")

    inv_rows = []
    malformed, empty_files, dup_names = 0, 0, 0
    seen_names = set()
    adxl_mins, adxl_maxs, itg_mins, itg_maxs, mma_mins, mma_maxs = [], [], [], [], [], []
    adxl_sat, itg_sat, mma_sat, total_samples = 0, 0, 0, 0
    rest_mag_adxl, rest_mag_mma = [], []

    for p in trial_files:
        name = p.name
        if name in seen_names:
            dup_names += 1
        seen_names.add(name)
        m = TRIAL_RE.match(name)
        act = m.group(1).upper() if m else "UNKNOWN"
        subj = m.group(2).upper() if m else p.parent.name.upper()
        rep = m.group(3).upper() if m else "UNKNOWN"
        kind = "fall" if act.startswith("F") else ("adl" if act.startswith("D") else "unknown")

        status = "OK"
        n_rows, n_cols = 0, 0
        try:
            # Fast parse: SisFall lines end with ';'
            txt = p.read_text(encoding="utf-8", errors="replace").replace(";", "")
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if not lines:
                status = "EMPTY"
                empty_files += 1
            else:
                arr = np.fromstring("\n".join(lines).replace(",", " "), sep=" ", dtype=np.float64)
                if arr.size % 9 != 0:
                    status = f"MALFORMED_COLS({arr.size})"
                    malformed += 1
                else:
                    mat = arr.reshape(-1, 9)
                    n_rows, n_cols = mat.shape
                    if not np.isfinite(mat).all():
                        status = "NON_FINITE"
                        malformed += 1
                    else:
                        total_samples += n_rows
                        adxl, itg, mma = mat[:, 0:3], mat[:, 3:6], mat[:, 6:9]
                        adxl_mins.append(adxl.min()); adxl_maxs.append(adxl.max())
                        itg_mins.append(itg.min()); itg_maxs.append(itg.max())
                        mma_mins.append(mma.min()); mma_maxs.append(mma.max())
                        adxl_sat += int((np.abs(adxl) >= 4095).any(axis=1).sum())
                        itg_sat += int((np.abs(itg) >= 32767).any(axis=1).sum())
                        mma_sat += int((np.abs(mma) >= 8191).any(axis=1).sum())
                        if act == "D01":  # quiet walking/standing sanity check
                            rest_mag_adxl.append(float(np.median(np.linalg.norm(adxl * ADXL_SCALE, axis=1))))
                            rest_mag_mma.append(float(np.median(np.linalg.norm(mma * MMA_SCALE, axis=1))))
        except Exception as exc:
            status = f"ERR:{exc}"
            malformed += 1

        inv_rows.append({
            "rel_path": str(p.relative_to(EXT_DIR)), "filename": name, "subject": subj,
            "cohort": "elder" if subj.startswith("SE") else "young",
            "activity": act, "type": kind, "trial": rep,
            "n_samples": n_rows, "n_cols": n_cols, "duration_sec_200hz": round(n_rows / 200.0, 3),
            "status": status,
        })

    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(OUT / "sisfall_file_inventory.csv", index=False)

    # Subject summary
    subj_rows = []
    for subj, g in inv_df.groupby("subject"):
        falls = g[g["type"] == "fall"]
        adls = g[g["type"] == "adl"]
        subj_rows.append({
            "subject": subj, "cohort": g["cohort"].iloc[0],
            "total_files": len(g), "fall_files": len(falls), "adl_files": len(adls),
            "fall_dur_sec": round(falls["duration_sec_200hz"].sum(), 1),
            "adl_dur_sec": round(adls["duration_sec_200hz"].sum(), 1),
            "adl_dur_hr": round(adls["duration_sec_200hz"].sum() / 3600.0, 4),
            "malformed_files": int((g["status"] != "OK").sum()),
        })
    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(OUT / "sisfall_subject_trial_summary.csv", index=False)

    # Verify frozen WEDA hashes
    manifest = json.loads(FROZEN_HASHES.read_text(encoding="utf-8"))
    bad_frozen = [r for r, h in manifest.items() if sha256_file(ROOT / r).lower() != h.lower()]
    assert not bad_frozen, f"Frozen mismatch: {bad_frozen}"

    summary = {
        "zip_sha256": zip_sha, "zip_mb": zip_mb, "zip_members": n_members,
        "total_trial_files": len(inv_df), "ok_files": int((inv_df["status"] == "OK").sum()),
        "malformed_files": malformed, "empty_files": empty_files, "duplicate_filenames": dup_names,
        "subjects_total": int(subj_df["subject"].nunique()),
        "subjects_young": int((subj_df["cohort"] == "young").sum()),
        "subjects_elder": int((subj_df["cohort"] == "elder").sum()),
        "fall_files": int((inv_df["type"] == "fall").sum()),
        "adl_files": int((inv_df["type"] == "adl").sum()),
        "fall_types": int(inv_df.loc[inv_df["type"] == "fall", "activity"].nunique()),
        "adl_types": int(inv_df.loc[inv_df["type"] == "adl", "activity"].nunique()),
        "total_adl_hours": round(float(inv_df.loc[inv_df["type"] == "adl", "duration_sec_200hz"].sum() / 3600.0), 3),
        "total_fall_hours": round(float(inv_df.loc[inv_df["type"] == "fall", "duration_sec_200hz"].sum() / 3600.0), 3),
        "total_samples": total_samples,
        "adxl_si_range_ms2": [round(min(adxl_mins) * ADXL_SCALE, 2), round(max(adxl_maxs) * ADXL_SCALE, 2)],
        "itg_si_range_rads": [round(min(itg_mins) * ITG_SCALE, 2), round(max(itg_maxs) * ITG_SCALE, 2)],
        "mma_si_range_ms2": [round(min(mma_mins) * MMA_SCALE, 2), round(max(mma_maxs) * MMA_SCALE, 2)],
        "adxl_sat_samples": adxl_sat, "itg_sat_samples": itg_sat, "mma_sat_samples": mma_sat,
        "d01_median_mag_adxl_ms2": round(float(np.median(rest_mag_adxl)), 3),
        "d01_median_mag_mma_ms2": round(float(np.median(rest_mag_mma)), 3),
        "frozen_weda_verified": len(manifest),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
