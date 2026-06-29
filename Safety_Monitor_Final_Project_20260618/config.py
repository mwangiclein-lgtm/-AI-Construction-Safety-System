"""
config.py — global project constants and helper routines.
"""

from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"
REPORT_DIR = Path(__file__).parent / "reports"
SCREENSHOT_DIR = Path(__file__).parent / "screenshots"
WEIGHTS_DIR = Path(__file__).parent / "weights"

def ensure_dirs():
    # Added runs and data dirs to ensure full pipeline works
    for folder in (LOG_DIR, REPORT_DIR, SCREENSHOT_DIR, WEIGHTS_DIR, Path("runs"), Path("dataset")):
        folder.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Person_With_Hardhat",
    1: "Person_No_Hardhat",
    2: "Person_With_Vest",
    3: "Person_No_Vest",
    4: "Hardhat",      # Equipment alone
    5: "Safety_Vest",  # Equipment alone
    6: "Person_With_Gloves",
    7: "Person_No_Gloves",
    8: "Person_With_Reflectors",
    9: "Person_No_Reflectors",
    10: "Person_With_Boots",
    11: "Person_No_Boots",
}

VIOLATION_CLASS_IDS = {1, 3, 7, 9, 11} # Person_No_Hardhat, Person_No_Vest, Person_No_Gloves, Person_No_Reflectors, Person_No_Boots
MACHINERY_CLASS_IDS = {} # No machinery class in the new schema, assuming it's not part of PPE detection

def is_violation_class(cls_id, names=None):
    return cls_id in VIOLATION_CLASS_IDS

def is_machinery(cls_id, names=None):
    return cls_id in MACHINERY_CLASS_IDS

def class_name(names, cls_id):
    return names.get(cls_id, f"Class_{cls_id}")

def prefer_gpu(device="auto"):
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        return "cpu"
    except ImportError:
        return "cpu"

FRAME_SKIP = 2
IMGSZ = 320
VIOLATION_THRESHOLD = 3
ALERT_INTERVAL = 3.0
RESTRICTED_ZONE = (0.0, 0.7, 1.0, 1.0)
