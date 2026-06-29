"""
augment_dataset.py — Apply offline augmentation to the training split
before training (optional — YOLOv8 also augments internally).
MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT
"""

import os
import argparse
import cv2
import numpy as np
from pathlib import Path

try:
    import albumentations as A
    ALBUMENTATIONS_OK = True
except ImportError:
    ALBUMENTATIONS_OK = False


# ─── Albumentations pipeline ──────────────────────────────────────────────────
def build_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
        A.GaussNoise(var_limit=(10, 50), p=0.3),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25,
                             val_shift_limit=15, p=0.3),
        A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.4),
    ], bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,
    ))


# ─── I/O helpers ──────────────────────────────────────────────────────────────

def load_labels(label_path: str):
    """Return list of (class_id, x_c, y_c, w, h) tuples."""
    rows = []
    if not os.path.exists(label_path):
        return rows
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                rows.append((int(parts[0]), *map(float, parts[1:])))
    return rows


def save_labels(label_path: str, labels):
    with open(label_path, "w") as f:
        for cls_id, x, y, w, h in labels:
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def augment_dataset(img_dir: str, lbl_dir: str,
                    out_img_dir: str, out_lbl_dir: str,
                    multiplier: int = 2):
    """
    For each image in img_dir, generate `multiplier` augmented copies
    and write them to out_img_dir / out_lbl_dir.
    Original images are also copied across unchanged (multiplier=0 skips augmentation).
    """
    if not ALBUMENTATIONS_OK:
        raise SystemExit("albumentations not installed. Run: pip install albumentations")

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    transform = build_transform()
    img_paths = sorted(Path(img_dir).glob("*.jpg")) + \
                sorted(Path(img_dir).glob("*.png")) + \
                sorted(Path(img_dir).glob("*.jpeg"))

    print(f"Found {len(img_paths)} images in {img_dir}")

    total_written = 0
    for img_path in img_paths:
        stem = img_path.stem
        lbl_path = Path(lbl_dir) / (stem + ".txt")

        image  = cv2.imread(str(img_path))
        if image is None:
            print(f"  ⚠  Cannot read {img_path}, skipping.")
            continue
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        labels    = load_labels(str(lbl_path))

        bboxes       = [(x, y, w, h) for _, x, y, w, h in labels]
        class_labels = [c for c, *_ in labels]

        # Copy original
        out_img = Path(out_img_dir) / img_path.name
        out_lbl = Path(out_lbl_dir) / lbl_path.name
        cv2.imwrite(str(out_img), image)
        save_labels(str(out_lbl), labels)
        total_written += 1

        # Generate augmented versions
        for aug_idx in range(multiplier):
            try:
                result = transform(image=image_rgb,
                                   bboxes=bboxes,
                                   class_labels=class_labels)
            except Exception as e:
                print(f"  ⚠  Augmentation error on {stem}: {e}")
                continue

            aug_img  = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
            aug_bbs  = result["bboxes"]
            aug_cls  = result["class_labels"]
            aug_lbls = [(c, *bb) for c, bb in zip(aug_cls, aug_bbs)]

            new_stem = f"{stem}_aug{aug_idx}"
            cv2.imwrite(str(Path(out_img_dir) / (new_stem + img_path.suffix)), aug_img)
            save_labels(str(Path(out_lbl_dir) / (new_stem + ".txt")), aug_lbls)
            total_written += 1

    print(f"Done. {total_written} images written to {out_img_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Offline dataset augmentation")
    p.add_argument("--img_dir",     default="dataset/train/images")
    p.add_argument("--lbl_dir",     default="dataset/train/labels")
    p.add_argument("--out_img_dir", default="dataset/train_aug/images")
    p.add_argument("--out_lbl_dir", default="dataset/train_aug/labels")
    p.add_argument("--multiplier",  default=2, type=int,
                   help="Number of augmented copies per original image")
    return vars(p.parse_args())


if __name__ == "__main__":
    augment_dataset(**parse_args())
