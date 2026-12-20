# Local Development Environment Report — D: Drive Configuration

**Generated:** 2026-12-02  
**Project Root:** [`D:\Fall_Detection_Latest`](file:///D:/Fall_Detection_Latest)  
**Environment Status:** **Software Stack & WEDA-FALL Dataset VERIFIED (PASS)**

---

## 1. Hardware & Operating System

| Property | Verified Value |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`, 64-bit AMD64) |
| CPU | Intel Core Ultra 5 125H (`Intel64 Family 6 Model 170 Stepping 4`) |
| CPU Cores | **14** physical cores / **18** logical processors |
| System RAM | **15.61 GB** total (`1.05 GB` free at verification time — close heavy apps before training) |
| GPU | No NVIDIA discrete GPU (`CUDA_VISIBLE_DEVICES=-1`; TensorFlow GPU count = `0`) |
| Execution Mode | Local CPU (oneDNN enabled via `TF_ENABLE_ONEDNN_OPTS=1`) |
| Disk — `D:` Drive | **250.00 GB** total / **135.32 GB** free |
| Disk — `C:` Drive | **224.72 GB** total / **3.69 GB** free (avoided for all project packages/caches) |

---

## 2. Python & Virtual Environment Paths (Verified on `D:`)

| Component | Path | Status |
|---|---|---|
| Existing Python 3.13 (preserved) | `C:\Python313\python.exe` (`Python 3.13.4`, 64-bit) | Intact & untouched |
| Official Python 3.12 Installer | `D:\Fall_Detection_Latest\tools\installers\python-3.12.10-amd64.exe` (`25.72 MB`) | Downloaded from `python.org` |
| Python 3.12 Installation | `D:\Fall_Detection_Latest\tools\python312\python.exe` (`Python 3.12.10`, 64-bit, `62.64 MB`) | Installed (`PrependPath=0`) |
| Project Virtual Environment | `D:\Fall_Detection_Latest\environments\fall-cnn-env` (`2,139.73 MB`, `43,829` files) | Active & verified |
| Venv Python Executable | `D:\Fall_Detection_Latest\environments\fall-cnn-env\Scripts\python.exe` | Verified via `sys.executable` |
| Venv pip Configuration | `D:\Fall_Detection_Latest\environments\fall-cnn-env\pip.ini` | `cache-dir = D:\Fall_Detection_Latest\packages\pip-cache` |

---

## 3. Redirected D: Drive Cache, Config & Temporary Paths

All project session variables are set inside [`activate_fall_env.ps1`](file:///D:/Fall_Detection_Latest/activate_fall_env.ps1) (session-scoped; global Windows environment variables were **not** modified):

| Variable | Configured Value (on `D:`) | Verified Behavior |
|---|---|---|
| `PYTHONUSERBASE` | `D:\Fall_Detection_Latest\packages\python-user-base` | Set in session |
| `PIP_CACHE_DIR` | `D:\Fall_Detection_Latest\packages\pip-cache` | Verified via `pip cache dir` → `d:\fall_detection_latest\packages\pip-cache` |
| `TEMP` / `TMP` | `D:\Fall_Detection_Latest\temp` | Verified via `tempfile.gettempdir()` → `D:\Fall_Detection_Latest\temp` |
| `JUPYTER_CONFIG_DIR` | `D:\Fall_Detection_Latest\config\jupyter` | Verified via `jupyter --paths` |
| `JUPYTER_DATA_DIR` | `D:\Fall_Detection_Latest\config\jupyter-data` | Verified via `jupyter --paths` |
| `JUPYTER_RUNTIME_DIR` | `D:\Fall_Detection_Latest\config\jupyter-runtime` | Verified via `jupyter --paths` |
| `IPYTHONDIR` | `D:\Fall_Detection_Latest\config\ipython` | Set in session |
| `MPLCONFIGDIR` | `D:\Fall_Detection_Latest\config\matplotlib` | Verified (`fontlist` cache written here: `0.13 MB`) |
| `KERAS_HOME` | `D:\Fall_Detection_Latest\config\keras` | Set in session & kernel `env` |
| `XDG_CACHE_HOME` | `D:\Fall_Detection_Latest\config\xdg-cache` | Set in session |

> **Pip 25 Note:** Setting `PIP_NO_CACHE_DIR=false` triggers a known pip 25 quirk that disables caching (`ERROR: pip cache commands can not function since cache is disabled`). `activate_fall_env.ps1` explicitly unsets `PIP_NO_CACHE_DIR` and `pip.ini` sets `cache-dir = D:\Fall_Detection_Latest\packages\pip-cache`, enabling caching strictly on `D:`.

---

## 4. Installed Dependency Versions & Locations

Full pinned environment freeze is recorded in [`requirements.txt`](file:///D:/Fall_Detection_Latest/requirements.txt). `pip check` reported **`No broken requirements found.`** All 15 requested packages are verified inside `D:\Fall_Detection_Latest\environments\fall-cnn-env\Lib\site-packages\`:

| Category | Package | Version | Installed Inside `D:` Venv |
|---|---|---|---|
| Core ML | `tensorflow` (CPU) | `2.19.0` | Yes |
| Core ML | `keras` (bundled dep) | `3.15.1` | Yes |
| Core ML | `numpy` | `2.1.3` | Yes (auto-resolved for TF 2.19.0) |
| Core ML | `pandas` | `3.1.2` | Yes |
| Core ML | `scipy` | `1.18.1` | Yes |
| Core ML | `scikit-learn` | `1.9.1` | Yes |
| Visualization | `matplotlib` | `3.11.2` | Yes |
| Visualization | `seaborn` | `0.13.2` | Yes |
| Notebook | `jupyter` | `1.1.1` | Yes |
| Notebook | `notebook` | `7.6.5` | Yes |
| Notebook | `ipykernel` | `7.4.0` | Yes |
| Notebook | `nbformat` | `5.11.1` | Yes |
| Utilities | `tqdm` | `4.70.1` | Yes |
| Utilities | `psutil` | `7.2.2` | Yes |
| Utilities | `joblib` | `1.6.0` | Yes |
| Utilities | `pillow` | `13.0.0` | Yes |

No `tensorflow-gpu`, CUDA, or cuDNN packages were installed.

---

## 5. TensorFlow CPU & Memory Verification

Executed via [`environment/verify_environment.py`](file:///D:/Fall_Detection_Latest/environment/verify_environment.py) (full JSON log saved to [`logs/verify_environment_latest.json`](file:///D:/Fall_Detection_Latest/logs/verify_environment_latest.json)):

- **TensorFlow Version:** `2.19.0`
- **Available Physical Devices:** `['CPU:/physical_device:CPU:0']` (`CPU = True`, `GPU = False`)
- **CPU Tensor Creation & Matrix Multiplication:** **PASS**
- **Synthetic Conv1D Model Test (`input=(128, 8)`, 673 params, 128 synthetic samples, batch size 32, 1 epoch):**
  - Completed cleanly in **`2.649 s`** (`loss=0.7172`, `accuracy=0.4609`)
  - Process RSS memory: `415.1 MB` before → `464.5 MB` after (`+49.3 MB`)

### Recommended CPU & Memory Settings (16 GB RAM, Intel Core Ultra 5 125H)
- Keep `TF_ENABLE_ONEDNN_OPTS=1` (enabled in `activate_fall_env.ps1`).
- Keep `intra_op` / `inter_op` threads configurable (`0` = TensorFlow auto-tune by default); if thermal throttling or UI lag occurs during 5-fold CV, optionally cap in a notebook cell via `tf.config.threading.set_intra_op_parallelism_threads(8)` and `tf.config.threading.set_inter_op_parallelism_threads(2)`.
- Close browser tabs / heavy apps before local 5-fold training (only `1.05 GB` free RAM was available during verification); run one fold at a time and keep `tf.keras.backend.clear_session(); gc.collect()` between folds (already implemented in `working_fall_detection_cnn.ipynb`).

---

## 6. Jupyter Verification

- **Kernel Registered:** `fall-detection-research` (display name: **`Fall-Detection-Research`**)
- **Kernelspec Path (on `D:`):** `D:\Fall_Detection_Latest\environments\fall-cnn-env\share\jupyter\kernels\fall-detection-research`
- **Kernel Environment Pinning:** `kernel.json` explicitly pins `TEMP`, `TMP`, `MPLCONFIGDIR`, `KERAS_HOME`, `PIP_CACHE_DIR`, `CUDA_VISIBLE_DEVICES=-1`, and `TF_ENABLE_ONEDNN_OPTS=1` to `D:`.
- **Live Kernel Execution Smoke Test (`nbclient`):** **PASS** — executed imports of `numpy`, `pandas`, `scipy`, `sklearn`, `matplotlib`, `seaborn`, and `tensorflow 2.19.0` inside `Fall-Detection-Research`, confirming `sys.executable` and `tempfile.gettempdir()` resolve strictly on `D:`.
- **Existing Working Notebook Check:** [`working_fall_detection_cnn.ipynb`](file:///D:/Fall_Detection_Latest/fall_detection_experiments/experiments/cnn_improvements/working_fall_detection_cnn.ipynb) opened cleanly via `nbformat` (`13` cells, nbformat `4.4`) without executing training or altering its contents.

---

## 7. WEDA-FALL Dataset Verification

- **Location:** `D:\Fall_Detection_Latest\data\weda-dataset\dataset\`
- **Status:** **`VERIFIED`**
- **Sampling folders present:** `5Hz`, `10Hz`, `25Hz`, `40Hz`, **`50Hz`** (plus `README.md`)
- **`50Hz` Activity Folders:** `19` total — **11 ADL folders** (`D01`–`D11`) and **8 Fall folders** (`F01`–`F08`)
- **CSV Files Matched in `50Hz`:** `1,781` `*_accel.csv` files (includes both `*_accel.csv` and `*_vertical_accel.csv` / auxiliary accel files if present) and `969` `*_gyro.csv` files
- **Verified Accelerometer Columns:** `['accel_time_list', 'accel_x_list', 'accel_y_list', 'accel_z_list']`
- **Verified Gyroscope Columns:** `['gyro_time_list', 'gyro_x_list', 'gyro_y_list', 'gyro_z_list']`
- **Derived Magnitude Channels (computed in pipeline):** `A`, `G`
- **`fall_timestamps.csv`:** Present and readable (`350` rows, columns `['filename', 'start_time', 'end_time']`)

---

## 8. Unavoidable Components Outside `D:` (Transparency Disclosure)

Every project file, Python 3.12 runtime, virtual environment, package, pip cache, Matplotlib cache, Jupyter config/kernelspec, and project temp directory resides on **`D:\Fall_Detection_Latest`**. The only items necessarily touching `C:` / Windows OS internals are:

1. **Pre-existing Python 3.13 (`C:\Python313\python.exe`)** — intentionally preserved untouched.
2. **Windows Installer / MSI Registration Metadata (`HKCU` registry & Windows `%LOCALAPPDATA%\Package Cache`)** — standard minimal registration files automatically written by the official `python.org` Windows installer (`InstallAllUsers=0`) so Windows tracks the installation cleanly for `py` launcher and Add/Remove Programs.
3. **PowerShell Default Execution Policy (`Restricted`)** — Windows ships with script execution restricted by default; no global registry policy was changed. Sessions use process-scoped `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (or user-approved `CurrentUser RemoteSigned`).
