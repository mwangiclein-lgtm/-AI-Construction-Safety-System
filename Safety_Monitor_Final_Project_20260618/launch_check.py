import sys
import importlib
import subprocess
from pathlib import Path
import psutil

def run_diagnostics():
    print("=" * 60)
    print(" CONSTRUCTION SITE SAFETY MONITOR — PRE-FLIGHT CHECK ")
    print("=" * 60)
    
    packages = [
        ("cv2", "opencv-python"),
        ("PIL", "Pillow"),
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
        ("numpy", "numpy"),
        ("yaml", "PyYAML"),
        ("psutil", "psutil")
    ]
    
    all_pass = True
    print("\n[1] Dependency Audit:")
    for mod, pkg in packages:
        try:
            importlib.import_module(mod)
            print(f"  PASS  {mod}")
        except ImportError:
            print(f"  FAIL  {mod} (Missing: pip install {pkg})")
            all_pass = False

    # Special check for pyttsx3 (voice alerts)
    try:
        importlib.import_module("pyttsx3")
        print("  PASS  pyttsx3")
    except ImportError:
        print("  WARN  pyttsx3 missing (Voice alerts will be disabled)")

    print("\n[2] System Environment:")
    try:
        import torch
        print(f"  Python: {sys.version.split()[0]}")
        print(f"  RAM:    {psutil.virtual_memory().available / (1024**3):.1f}GB available")
        print(f"  CUDA:   {'AVAILABLE' if torch.cuda.is_available() else 'CPU ONLY'}")
    except Exception as e:
        print(f"  FAIL  Hardware check: {e}")
        all_pass = False

    print("\n[3] Project Files:")
    # Create required dirs using existing config logic
    try:
        from config import ensure_dirs
        ensure_dirs()
        print("  PASS  Directories verified")
    except ImportError:
        print("  FAIL  config.py missing")
        all_pass = False

    paths = ["app.py", "body_tracker.py", "tracker_integration.py"]
    for p in paths:
        exists = Path(p).exists()
        print(f"  {'PASS' if exists else 'FAIL'}  {p}")
        if not exists: all_pass = False

    if all_pass:
        print("\nSUCCESS: All systems ready. Launching application...")
        try:
            subprocess.Popen([sys.executable, "app.py"])
        except Exception as e:
            print(f"CRITICAL: Failed to launch app.py: {e}")
    else:
        print("\nCRITICAL: Diagnostics failed. Please fix the FAIL items above.")
        print("Try running: pip install -r requirements.txt")
        sys.exit(1)

if __name__ == "__main__":
    run_diagnostics()