"""
train.py — YOLOv8 PPE Detection Training Script
MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT
"""

import argparse
import os
from pathlib import Path

# ─── Defaults ─────────────────────────────────────────────────────────────────
DEFAULTS = dict(
    data     = "dataset/data.yaml",
    model    = "yolov8s.pt",          # nano=yolov8n.pt  medium=yolov8m.pt
    epochs   = 100,
    imgsz    = 1280,                  # Increased resolution for small object details
    batch    = -1,                    # Set to -1 to enable AutoBatch (automatic VRAM benchmarking)
    patience = 20,
    project  = "runs/train",
    name     = "ppe_detector_v1",
    device   = "0",                   # "0" = first GPU; "cpu" for CPU-only
)


def train(cfg: dict):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics not installed. Run: pip install ultralytics")

    print("\n" + "═" * 60)
    print("  PPE Detection — YOLOv8 Training")
    print("  MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT")
    print("═" * 60)

    if not Path(cfg["data"]).exists():
        raise FileNotFoundError(
            f"data.yaml not found at '{cfg['data']}'. "
            "Download your dataset first (see download_dataset.py)."
        )

    print(f"\n  Model    : {cfg['model']}")
    print(f"  Data     : {cfg['data']}")
    print(f"  Epochs   : {cfg['epochs']}")
    print(f"  Image sz : {cfg['imgsz']}")
    print(f"  Batch    : {cfg['batch']}")
    print(f"  Device   : {cfg['device']}")

    if cfg["device"] != "cpu":
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print(f"  GPU Name : {torch.cuda.get_device_name(0)}")
            print(f"  VRAM     : {free/(1024**3):.2f} GB free / {total/(1024**3):.2f} GB total")
        else:
            print("  ⚠ CUDA device requested but not available. Falling back to default.")
    print()

    model = YOLO(cfg["model"])   # downloads pre-trained weights on first run

    results = model.train(
        data      = cfg["data"],
        epochs    = cfg["epochs"],
        imgsz     = cfg["imgsz"],
        batch     = cfg["batch"],
        device    = cfg["device"],
        patience  = cfg["patience"],
        project   = cfg["project"],
        name      = cfg["name"],
        # Small object detection tuning
        box       = 10.0,             # Emphasize bounding box accuracy
        cls       = 1.0,              # Emphasize correct classification
        multi_scale = True,           # Train on multiple resolutions for better scaling
        # Augmentation tuning
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        flipud    = 0.0,        # never flip vertically for this task
        mosaic    = 1.0,
        # Logging
        exist_ok  = True,
        verbose   = True,
    )

    best_map50 = results.results_dict.get("metrics/mAP50(B)", "N/A")
    print("\n" + "═" * 60)
    print(f"  Training complete.  Best mAP@50 = {best_map50}")
    weights = Path(cfg["project"]) / cfg["name"] / "weights" / "best.pt"
    print(f"  Best weights saved to: {weights}")
    print("═" * 60 + "\n")
    return str(weights)


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 PPE detector")
    for key, val in DEFAULTS.items():
        p.add_argument(f"--{key}", default=val,
                       type=type(val) if not isinstance(val, str) else str)
    return vars(p.parse_args())


if __name__ == "__main__":
    args = parse_args()
    train(args)
