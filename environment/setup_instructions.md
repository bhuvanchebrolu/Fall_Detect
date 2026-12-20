# Environment Setup & Usage Instructions (D: Drive Only)

All project runtimes, virtual environments, package caches, Jupyter/Matplotlib configs, and temp files are contained under [`D:\Fall_Detection_Latest`](file:///D:/Fall_Detection_Latest).

---

## 1. Activate the Environment (Every New PowerShell Session)

```powershell
cd D:\Fall_Detection_Latest
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\activate_fall_env.ps1
```

> **Optional one-time convenience** (if you don't want to type `Set-ExecutionPolicy` every session):
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```
> After running that once, future sessions only need:
> ```powershell
> cd D:\Fall_Detection_Latest
> .\activate_fall_env.ps1
> ```

### Deactivate the Environment
```powershell
deactivate
```

---

## 2. Run the Reusable Environment Verification Script

After activating the environment:
```powershell
python environment\verify_environment.py
```
To save a structured JSON snapshot to `logs/`:
```powershell
python environment\verify_environment.py --json-out logs\verify_environment_latest.json
```

---

## 3. Launch Jupyter Notebook & Select Kernel

From `D:\Fall_Detection_Latest`:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\launch_jupyter.ps1
```
*(Pass `-Lab` to launch JupyterLab instead: `.\launch_jupyter.ps1 -Lab`.)*

Inside Jupyter:
1. Open `fall_detection_experiments/experiments/cnn_improvements/working_fall_detection_cnn.ipynb`.
2. Verify the top-right kernel badge displays **`Fall-Detection-Research`** (if not, click **Kernel → Change Kernel → Fall-Detection-Research**).

---

## 4. Installing Additional Dependencies Safely (Strictly on `D:`)

Always activate `fall-cnn-env` first so `PIP_CACHE_DIR` (`D:\Fall_Detection_Latest\packages\pip-cache`) and `TEMP`/`TMP` (`D:\Fall_Detection_Latest\temp`) are active:

```powershell
cd D:\Fall_Detection_Latest
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\activate_fall_env.ps1
python -m pip install <package-name>
python -m pip check
```

To recreate the exact verified environment from scratch on `D:`:
```powershell
D:\Fall_Detection_Latest\tools\python312\python.exe -m venv D:\Fall_Detection_Latest\environments\fall-cnn-env
# Then activate and run:
python -m pip install -r requirements.txt
```

> **Important:** Never upgrade `numpy` blindly after installing `tensorflow==2.19.0` (`tensorflow==2.19.0` requires `numpy<2.2.0`; currently pinned at `numpy==2.1.3`).

---

## 5. Placing the WEDA-FALL Dataset Locally

Download the WEDA-FALL dataset (`keyasofficial/weda-dataset` on Kaggle) and extract it so the layout matches:

```text
D:\Fall_Detection_Latest\data\weda-dataset\dataset\
├── 50Hz\
│   ├── D01\   (*_accel.csv, *_gyro.csv)
│   ├── ...
│   ├── D11\
│   ├── F01\
│   ├── ...
│   └── F08\
└── fall_timestamps.csv
```

Then run `python environment\verify_environment.py` to confirm `WEDA Dataset : VERIFIED`. Note that `working_fall_detection_cnn.ipynb` automatically detects `data/weda-dataset/dataset` when run from `D:\Fall_Detection_Latest`!
