"""
evaluate.py — Run evaluation on the held-out test split and print/save metrics.
MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT
"""

import argparse
import csv
import os
from pathlib import Path
from datetime import datetime


def evaluate(weights: str, data: str, imgsz: int = 640,
             conf: float = 0.25, iou: float = 0.45):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics not installed. Run: pip install ultralytics")

    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not Path(data).exists():
        raise FileNotFoundError(f"data.yaml not found: {data}")

    print("\n" + "═" * 60)
    print("  PPE Detector — Evaluation on Test Split")
    print("  MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT")
    print("═" * 60)
    print(f"  Weights : {weights}")
    print(f"  Data    : {data}")
    print()

    model   = YOLO(weights)
    metrics = model.val(
        data   = data,
        split  = "test",
        imgsz  = imgsz,
        conf   = conf,
        iou    = iou,
        verbose = True,
    )

    precision = metrics.box.p.mean()
    recall    = metrics.box.r.mean()
    map50     = metrics.box.map50
    map50_95  = metrics.box.map
    # F1 = harmonic mean of P and R
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    print("\n" + "─" * 40)
    print(f"  Precision   : {precision:.4f}")
    print(f"  Recall      : {recall:.4f}")
    print(f"  F1 Score    : {f1:.4f}")
    print(f"  mAP@50      : {map50:.4f}   (target ≥ 0.75)")
    print(f"  mAP@50-95   : {map50_95:.4f}  (target ≥ 0.50)")
    print("─" * 40)

    # Pass / fail guidance
    if map50 >= 0.75:
        print("  ✔  mAP@50 target MET.")
    else:
        print("  ✘  mAP@50 below 0.75 — consider more data or hyperparameter tuning.")

    # Per-class breakdown
    class_names = metrics.names
    print("\n  Per-class results:")
    print(f"  {'Class':<25} {'P':>7} {'R':>7} {'AP50':>8}")
    print("  " + "─" * 52)
    for i, name in class_names.items():
        p_val  = metrics.box.p[i]  if i < len(metrics.box.p)  else 0
        r_val  = metrics.box.r[i]  if i < len(metrics.box.r)  else 0
        ap_val = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
        print(f"  {name:<25} {p_val:>7.4f} {r_val:>7.4f} {ap_val:>8.4f}")

    # Save results to CSV
    os.makedirs("logs", exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"logs/eval_results_{ts}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "ap50"])
        for i, name in class_names.items():
            p_val  = metrics.box.p[i]    if i < len(metrics.box.p)    else 0
            r_val  = metrics.box.r[i]    if i < len(metrics.box.r)    else 0
            ap_val = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
            w.writerow([name, f"{p_val:.4f}", f"{r_val:.4f}", f"{ap_val:.4f}"])
        w.writerow([])
        w.writerow(["Overall", f"{precision:.4f}", f"{recall:.4f}", f"{map50:.4f}"])
        w.writerow(["mAP@50-95", "", "", f"{map50_95:.4f}"])
        w.writerow(["F1", "", "", f"{f1:.4f}"])

    print(f"\n  Results saved → {csv_path}")
    print("═" * 60 + "\n")
    return metrics


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained PPE YOLOv8 model")
    p.add_argument("--weights", default="runs/train/ppe_detector_v1/weights/best.pt")
    p.add_argument("--data",    default="dataset/data.yaml")
    p.add_argument("--imgsz",   default=640,  type=int)
    p.add_argument("--conf",    default=0.25, type=float)
    p.add_argument("--iou",     default=0.45, type=float)
    return vars(p.parse_args())


if __name__ == "__main__":
    evaluate(**parse_args())
