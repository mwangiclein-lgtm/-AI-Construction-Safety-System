"""
model_utils.py — YOLO model discovery and loading helpers.
"""

import sys
from pathlib import Path

from config import WEIGHTS_DIR

def load_yolo(path: Path):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Failed to load dependencies (ultralytics/torch/cv2). "
            "Install Microsoft Visual C++ Redistributable (X64) and run:\n"
            "pip install ultralytics"
        ) from exc

    try:
        return YOLO(str(path))
    except Exception as exc:
        msg = str(exc)
        if "1114" in msg or "DLL" in msg or "visual c++" in msg.lower():
            raise RuntimeError(
                "Failed to load dependencies (ultralytics/torch/cv2). "
                "Install Microsoft Visual C++ Redistributable (X64) and run:\n"
                "pip install ultralytics"
            ) from exc
        raise RuntimeError(f"Error loading model: {msg}") from exc


def find_latest_model(search_dirs: list[Path]):
    candidates = []
    for d in search_dirs:
        if not d:
            continue
        d = Path(d)
        if not d.exists():
            continue
        candidates.extend([p for p in d.rglob("*.pt") if p.is_file()])
        candidates.extend([p for p in d.rglob("*best.pt") if p.is_file()])
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def resolve_model_path(user_path: str | None) -> str:
    if user_path:
        candidate = Path(user_path).expanduser()
        if candidate.exists():
            return str(candidate)

    latest = find_latest_model([WEIGHTS_DIR, Path("runs/train")])
    if latest:
        return str(latest)

    try:
        from ultralytics import YOLO
        _ = YOLO("yolov8n.pt")
    except Exception:
        pass
    return "yolov8n.pt"
