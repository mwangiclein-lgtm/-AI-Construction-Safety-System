"""
setup_environment.py — environment repair and dependency bootstrap.
"""

import sys
import subprocess
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).parent
WEIGHTS_DIR = REPO_ROOT / "weights"

PYTORCH_INDEX = "https://download.pytorch.org/whl/cpu"

def _run_pip(args):
    command = [sys.executable, "-m", "pip"] + args
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.returncode == 0, result.stdout + result.stderr

def _upgrade_pip():
    print("Upgrading pip...")
    success, output = _run_pip(["install", "--upgrade", "pip"])
    if not success:
        print("WARNING: pip upgrade failed.")
    return success

def _uninstall_broken():
    print("Removing existing torch packages...")
    _run_pip(["uninstall", "-y", "torch", "torchvision", "torchaudio"])

def _install_packages():
    print("Installing CPU PyTorch packages...")
    success, output = _run_pip([
        "install",
        "torch==2.2.0",
        "torchvision==0.17.0",
        "torchaudio==2.2.0",
        "--index-url",
        PYTORCH_INDEX,
    ])
    if not success:
        print("ERROR: Failed to install PyTorch CPU packages.")
        return False

    print("Installing project dependencies...")
    return _run_pip([
        "install",
        "ultralytics==8.2.0",
        "opencv-python==4.9.0.80",
        "Pillow>=10.3.0",
        "numpy>=1.26.0",
        "matplotlib",
        "seaborn",
        "pandas",
        "albumentations>=1.4.0",
    ])[0]

def _verify_import(module_name, alias=None):
    name = alias or module_name
    try:
        __import__(module_name)
        print(f"{name}: OK")
        return True
    except Exception as exc:
        print(f"{name}: FAIL ({exc})")
        return False

def _download_default_model():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics import YOLO
    except Exception as exc:
        print(f"Unable to import ultralytics for model download: {exc}")
        return False

    print("Downloading yolov8n.pt if not present...")
    try:
        _ = YOLO("yolov8n.pt")
    except Exception as exc:
        print(f"Warning: default model download failed: {exc}")

    local_model = Path("yolov8n.pt")
    if local_model.exists():
        target = WEIGHTS_DIR / "yolov8n.pt"
        if not target.exists():
            shutil.move(str(local_model), str(target))
        return True

    cache_dir = Path.home() / ".cache" / "ultralytics"
    if cache_dir.exists():
        found = list(cache_dir.rglob("yolov8n.pt"))
        if found:
            target = WEIGHTS_DIR / "yolov8n.pt"
            if not target.exists():
                shutil.copy2(found[0], target)
            return True

    print("yolov8n.pt not found in current folder or ultralytics cache.")
    return False

def _repair():
    print("Starting environment repair...\n")
    success = True

    if sys.version_info < (3, 10):
        print("Python 3.10 or newer is required.\n")
        return 1

    _upgrade_pip()
    _uninstall_broken()

    if not _install_packages():
        success = False

    print("\nVerifying imports...")
    import_ok = [
        _verify_import("torch"),
        _verify_import("cv2"),
        _verify_import("ultralytics"),
        _verify_import("PIL", "Pillow"),
    ]
    if not all(import_ok):
        success = False

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model_ok = any(WEIGHTS_DIR.rglob("*.pt"))
    if not model_ok:
        model_ok = _download_default_model()
    if not model_ok:
        print("Model download failed.")
        success = False

    print("\nEnvironment summary:")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Dependencies: {'PASS' if all(import_ok) else 'FAIL'}")
    print(f"Model available: {'PASS' if model_ok else 'FAIL'}")
    print(f"Overall: {'PASS' if success else 'FAIL'}")
    return 0 if success else 1

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Repair environment for PPE Safety Monitor.")
    parser.add_argument("--repair", action="store_true", help="Repair the Python environment and install dependencies.")
    args = parser.parse_args()
    if args.repair:
        raise SystemExit(_repair())
    parser.print_help()
