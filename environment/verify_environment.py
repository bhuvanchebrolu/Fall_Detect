"""Reusable environment, TensorFlow CPU, Jupyter, and WEDA dataset verification script.

Usage (after activating fall-cnn-env):
    python environment/verify_environment.py
    python environment/verify_environment.py --json-out logs/verify_env.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_VENV_ROOT = PROJECT_ROOT / "environments" / "fall-cnn-env"
EXPECTED_DATASET_ROOT = PROJECT_ROOT / "data" / "weda-dataset" / "dataset"
WORKING_NOTEBOOK = (
    PROJECT_ROOT
    / "fall_detection_experiments"
    / "experiments"
    / "cnn_improvements"
    / "working_fall_detection_cnn.ipynb"
)

REQUIRED_PACKAGES = [
    ("tensorflow", "tensorflow"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("jupyter", "jupyter"),
    ("notebook", "notebook"),
    ("ipykernel", "ipykernel"),
    ("nbformat", "nbformat"),
    ("tqdm", "tqdm"),
    ("psutil", "psutil"),
    ("joblib", "joblib"),
    ("pillow", "PIL"),
]

D_DRIVE_ENV_VARS = [
    "PYTHONUSERBASE",
    "PIP_CACHE_DIR",
    "PIP_NO_CACHE_DIR",
    "TEMP",
    "TMP",
    "JUPYTER_CONFIG_DIR",
    "JUPYTER_DATA_DIR",
    "JUPYTER_RUNTIME_DIR",
    "IPYTHONDIR",
    "MPLCONFIGDIR",
    "KERAS_HOME",
    "XDG_CACHE_HOME",
]


def check_packages() -> dict:
    results = {}
    for display_name, mod_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", None)
            if ver is None:
                from importlib.metadata import version

                ver = version(display_name)
            mod_file = getattr(mod, "__file__", None)
            on_d_venv = bool(
                mod_file
                and str(Path(mod_file).resolve()).lower().startswith(
                    str(EXPECTED_VENV_ROOT.resolve()).lower()
                )
            )
            results[display_name] = {
                "installed": True,
                "version": str(ver),
                "path": str(Path(mod_file).resolve()) if mod_file else "namespace/builtin",
                "inside_d_venv": on_d_venv,
            }
        except Exception as exc:
            results[display_name] = {
                "installed": False,
                "error": str(exc),
                "inside_d_venv": False,
            }
    return results


def check_hardware() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    disk_d = shutil.disk_usage("D:\\")
    disk_c = shutil.disk_usage("C:\\")
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_used_percent": vm.percent,
        "disk_d_total_gb": round(disk_d.total / (1024**3), 2),
        "disk_d_free_gb": round(disk_d.free / (1024**3), 2),
        "disk_c_total_gb": round(disk_c.total / (1024**3), 2),
        "disk_c_free_gb": round(disk_c.free / (1024**3), 2),
    }


def check_tensorflow_cpu() -> dict:
    import numpy as np
    import psutil
    import tensorflow as tf

    proc = psutil.Process(os.getpid())
    ram_before_mb = proc.memory_info().rss / (1024**2)

    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    all_devs = [f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()]

    # 1. Tensor creation & matrix multiplication on CPU
    with tf.device("/CPU:0"):
        a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
        b = tf.constant([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=tf.float32)
        c = tf.linalg.matmul(a, b)
        matmul_ok = bool(np.allclose(c.numpy(), [[58.0, 64.0], [139.0, 154.0]]))

    # 2. Small synthetic Conv1D model + 1 epoch training (NOT real WEDA data)
    rng = np.random.default_rng(42)
    X_syn = rng.normal(0.0, 1.0, size=(128, 128, 8)).astype(np.float32)
    y_syn = rng.integers(0, 2, size=(128,)).astype(np.float32)

    t0 = time.perf_counter()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(128, 8)),
            tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    hist = model.fit(X_syn, y_syn, epochs=1, batch_size=32, verbose=0)
    elapsed_sec = round(time.perf_counter() - t0, 3)

    ram_after_mb = proc.memory_info().rss / (1024**2)

    return {
        "tf_version": tf.__version__,
        "cpu_detected": len(cpus) > 0,
        "cpu_count_tf": len(cpus),
        "gpu_available": len(gpus) > 0,
        "gpu_count_tf": len(gpus),
        "available_devices": all_devs,
        "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
        "tensor_matmul_passed": matmul_ok,
        "synthetic_conv1d_params": int(model.count_params()),
        "synthetic_epoch_1_loss": round(float(hist.history["loss"][0]), 4),
        "synthetic_epoch_1_acc": round(float(hist.history["accuracy"][0]), 4),
        "synthetic_epoch_elapsed_sec": elapsed_sec,
        "process_ram_before_mb": round(ram_before_mb, 1),
        "process_ram_after_mb": round(ram_after_mb, 1),
        "process_ram_delta_mb": round(ram_after_mb - ram_before_mb, 1),
    }


def check_jupyter() -> dict:
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager

    ksm = KernelSpecManager()
    specs = ksm.find_kernel_specs()

    target_key = None
    target_path = None
    for k, p in specs.items():
        if k.lower() == "fall-detection-research":
            target_key = k
            target_path = p
            break

    nb_ok = False
    nb_cells = 0
    nb_err = None
    if WORKING_NOTEBOOK.is_file():
        try:
            nb = nbformat.read(WORKING_NOTEBOOK, as_version=4)
            nb_ok = True
            nb_cells = len(nb.cells)
        except Exception as exc:
            nb_err = str(exc)
    else:
        nb_err = f"Notebook not found: {WORKING_NOTEBOOK}"

    return {
        "registered_kernels": specs,
        "target_kernel_found": target_key is not None,
        "target_kernel_name": target_key,
        "target_kernel_path": target_path,
        "target_kernel_on_d_drive": bool(
            target_path and target_path.lower().startswith("d:\\")
        ),
        "working_notebook_path": str(WORKING_NOTEBOOK),
        "working_notebook_readable": nb_ok,
        "working_notebook_cell_count": nb_cells,
        "working_notebook_error": nb_err,
    }


def check_dataset() -> dict:
    import pandas as pd

    dir_50 = EXPECTED_DATASET_ROOT / "50Hz"
    ts_csv = EXPECTED_DATASET_ROOT / "fall_timestamps.csv"

    info = {
        "dataset_root": str(EXPECTED_DATASET_ROOT),
        "dir_50hz_exists": dir_50.is_dir(),
        "fall_timestamps_exists": ts_csv.is_file(),
        "adl_folders": [],
        "fall_folders": [],
        "accel_csv_count": 0,
        "gyro_csv_count": 0,
        "sample_accel_columns": [],
        "sample_gyro_columns": [],
        "timestamps_columns": [],
        "timestamps_row_count": 0,
        "status": "MISSING",
    }

    if dir_50.is_dir():
        subfolders = sorted(p.name for p in dir_50.iterdir() if p.is_dir())
        info["adl_folders"] = [f for f in subfolders if f.upper().startswith("D")]
        info["fall_folders"] = [f for f in subfolders if f.upper().startswith("F")]
        accel_files = sorted(dir_50.rglob("*_accel.csv"))
        gyro_files = sorted(dir_50.rglob("*_gyro.csv"))
        info["accel_csv_count"] = len(accel_files)
        info["gyro_csv_count"] = len(gyro_files)

        if accel_files:
            info["sample_accel_columns"] = pd.read_csv(accel_files[0], nrows=5).columns.tolist()
        if gyro_files:
            info["sample_gyro_columns"] = pd.read_csv(gyro_files[0], nrows=5).columns.tolist()

    if ts_csv.is_file():
        ts_df = pd.read_csv(ts_csv)
        info["timestamps_columns"] = ts_df.columns.tolist()
        info["timestamps_row_count"] = int(len(ts_df))

    if (
        info["dir_50hz_exists"]
        and info["fall_timestamps_exists"]
        and len(info["adl_folders"]) > 0
        and len(info["fall_folders"]) > 0
        and info["accel_csv_count"] > 0
        and info["gyro_csv_count"] > 0
    ):
        info["status"] = "VERIFIED"
    elif info["dir_50hz_exists"] and (
        info["accel_csv_count"] == 0 and not info["fall_timestamps_exists"]
    ):
        info["status"] = "MISSING_FILES_EMPTY_DIRECTORY"
    else:
        info["status"] = "INCOMPLETE"

    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Fall Detection D: Drive Environment")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    exe_resolved = str(Path(sys.executable).resolve())
    in_expected_venv = exe_resolved.lower().startswith(
        str(EXPECTED_VENV_ROOT.resolve()).lower()
    )
    tempdir = str(Path(tempfile.gettempdir()).resolve())

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version.split()[0],
            "executable": exe_resolved,
            "inside_expected_d_venv": in_expected_venv,
            "tempdir_resolved": tempdir,
            "tempdir_on_d_drive": tempdir.lower().startswith("d:\\"),
        },
        "env_vars": {k: os.environ.get(k, "<NOT SET>") for k in D_DRIVE_ENV_VARS},
        "hardware": check_hardware(),
        "packages": check_packages(),
        "tensorflow_cpu": check_tensorflow_cpu(),
        "jupyter": check_jupyter(),
        "dataset": check_dataset(),
    }

    print("=== Fall Detection Environment Verification ===")
    print(f"Python         : {report['python']['version']} ({report['python']['executable']})")
    print(f"In D: Venv     : {report['python']['inside_expected_d_venv']}")
    print(f"Temp Directory : {report['python']['tempdir_resolved']} (on D: {report['python']['tempdir_on_d_drive']})")
    hw = report["hardware"]
    print(
        f"Hardware       : {hw['physical_cpu_cores']} physical / {hw['logical_cpu_cores']} logical cores | "
        f"RAM {hw['ram_available_gb']}/{hw['ram_total_gb']} GB free | "
        f"D: {hw['disk_d_free_gb']}/{hw['disk_d_total_gb']} GB free"
    )
    tf_r = report["tensorflow_cpu"]
    print(
        f"TensorFlow     : {tf_r['tf_version']} | CPU={tf_r['cpu_detected']} | GPU={tf_r['gpu_available']} | "
        f"MatMul={tf_r['tensor_matmul_passed']} | Conv1D 1-epoch={tf_r['synthetic_epoch_elapsed_sec']}s "
        f"(RAM +{tf_r['process_ram_delta_mb']} MB, total {tf_r['process_ram_after_mb']} MB)"
    )
    jp = report["jupyter"]
    print(
        f"Jupyter Kernel : found={jp['target_kernel_found']} ({jp['target_kernel_path']}) | "
        f"Notebook readable={jp['working_notebook_readable']} ({jp['working_notebook_cell_count']} cells)"
    )
    ds = report["dataset"]
    print(
        f"WEDA Dataset   : {ds['status']} | ADL folders={len(ds['adl_folders'])}, "
        f"Fall folders={len(ds['fall_folders'])}, accel={ds['accel_csv_count']}, "
        f"gyro={ds['gyro_csv_count']}, timestamps={ds['fall_timestamps_exists']}"
    )

    missing_pkgs = [k for k, v in report["packages"].items() if not v.get("installed")]
    non_d_pkgs = [k for k, v in report["packages"].items() if v.get("installed") and not v.get("inside_d_venv")]
    print(f"Packages       : {len(report['packages']) - len(missing_pkgs)}/{len(report['packages'])} installed | missing={missing_pkgs} | outside_D_venv={non_d_pkgs}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {out_p}")

    ok = (
        report["python"]["inside_expected_d_venv"]
        and not missing_pkgs
        and not non_d_pkgs
        and tf_r["cpu_detected"]
        and tf_r["tensor_matmul_passed"]
        and jp["target_kernel_found"]
        and jp["working_notebook_readable"]
    )
    print(f"OVERALL STACK CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
