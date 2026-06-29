"""
run_inference.py — Frame overlay and batch video inference utilities.
"""

import cv2
import csv
from datetime import datetime
from pathlib import Path

from config import CLASS_NAMES, VIOLATION_CLASS_IDS

BANNER_HEIGHT = 42

def overlay_violation(frame, severity: str):
    if severity == "SAFE":
        return frame

    h, w = frame.shape[:2]
    colors = {
        "CRITICAL": (0, 0, 180),
        "HIGH": (0, 120, 220),
        "MEDIUM": (0, 180, 220),
    }
    color = colors.get(severity, (0, 0, 0))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, BANNER_HEIGHT), color, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f"SAFETY ALERT: {severity}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def run_video_inference(model_path, video_path, output_path, conf=0.4):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is required for video inference.") from exc

    model = YOLO(str(model_path))
    video_path = str(video_path)
    output_path = str(output_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    log_path = out_path.with_suffix(".csv")
    log_rows = []
    frame_index = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf, verbose=False)[0]
        annotated = frame.copy()
        if results is not None:
            try:
                annotated = results.plot() if hasattr(results, "plot") else frame.copy()
            except Exception:
                annotated = frame.copy()

        violations = 0
        if getattr(results, "boxes", None):
            for box in results.boxes:
                cls = int(getattr(box, "cls", [0])[0])
                confidence = float(getattr(box, "conf", [0.0])[0])
                if cls in VIOLATION_CLASS_IDS:
                    violations += 1
                    log_rows.append([
                        datetime.now().isoformat(),
                        frame_index,
                        cls,
                        CLASS_NAMES.get(cls, "Unknown"),
                        f"{confidence:.3f}"
                    ])

        severity = "SAFE"
        if violations > 5:
            severity = "CRITICAL"
        elif violations > 2:
            severity = "HIGH"
        elif violations > 0:
            severity = "MEDIUM"

        annotated = overlay_violation(annotated, severity)
        writer.write(annotated)
        frame_index += 1

    cap.release()
    writer.release()

    with open(log_path, "w", newline="", encoding="utf-8") as csvfile:
        writer_csv = csv.writer(csvfile)
        writer_csv.writerow(["timestamp", "frame", "class_id", "class_name", "confidence"])
        writer_csv.writerows(log_rows)

    return str(out_path), str(log_path)
