"""
clean_dataset.py — PPE Dataset Cleaning Pipeline
Supports SH17, Roboflow YOLOv8-format, and any CSV/annotation dataset.
MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT

Usage:
    python clean_dataset.py --dataset_dir dataset/
    python clean_dataset.py --dataset_dir SH17dataset/ --split train
    python clean_dataset.py --dataset_dir dataset/ --report_only
"""

import os
import argparse
import shutil
import csv
import hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, UnidentifiedImageError

# ─── Configuration ─────────────────────────────────────────────────────────
SUPPORTED_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_IMAGE_DIM     = 32
MAX_ASPECT_RATIO  = 20.0
MIN_BBOX_AREA     = 0.0001
MAX_BBOX_AREA     = 1.0
LOG_DIR           = "logs"
CLEANED_DIR       = "dataset_cleaned"

DEFAULT_CLASS_NAMES = {
    0: "Person_With_Hardhat",
    1: "Person_No_Hardhat",
    2: "Person_With_Vest",
    3: "Person_No_Vest",
    4: "Hardhat",
    5: "Safety_Vest",
}

VIOLATION_IDS = {1, 3}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — LABEL FILE PARSING
# ══════════════════════════════════════════════════════════════════════════════

def parse_label_file(label_path: str) -> pd.DataFrame:
    """Parse one YOLO .txt label file into a DataFrame."""
    rows = []
    try:
        with open(label_path) as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    rows.append({
                        "file": label_path, "line": line_no,
                        "raw": line, "parse_error": True,
                        "class_id": None, "x_c": None,
                        "y_c": None, "w": None, "h": None,
                    })
                    continue
                try:
                    cls = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    rows.append({
                        "file": label_path, "line": line_no,
                        "raw": line, "parse_error": False,
                        "class_id": cls, "x_c": xc,
                        "y_c": yc, "w": bw, "h": bh,
                    })
                except ValueError:
                    rows.append({
                        "file": label_path, "line": line_no,
                        "raw": line, "parse_error": True,
                        "class_id": None, "x_c": None,
                        "y_c": None, "w": None, "h": None,
                    })
    except Exception as e:
        rows.append({
            "file": label_path, "line": 0,
            "raw": str(e), "parse_error": True,
            "class_id": None, "x_c": None,
            "y_c": None, "w": None, "h": None,
        })
    return pd.DataFrame(rows)


def load_all_labels(dataset_dir: str,
                    splits=("train", "valid", "test")) -> pd.DataFrame:
    """Walk dataset directory and parse every .txt annotation file."""
    frames = []
    dataset_path = Path(dataset_dir)

    for split in splits:
        label_dir = dataset_path / split / "labels"
        if not label_dir.exists():
            label_dir = dataset_path / "labels"
        if not label_dir.exists():
            continue
        for lf in sorted(label_dir.glob("*.txt")):
            df = parse_label_file(str(lf))
            df["split"] = split
            df["stem"]  = lf.stem
            frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — IMAGE VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_images(dataset_dir: str,
                    splits=("train", "valid", "test")) -> pd.DataFrame:
    """Check every image for corruption, size, and duplicates."""
    records    = []
    seen_hashes = {}
    dataset_path = Path(dataset_dir)

    for split in splits:
        img_dir = dataset_path / split / "images"
        if not img_dir.exists():
            img_dir = dataset_path / "images"
        if not img_dir.exists():
            continue

        img_files = [f for f in img_dir.iterdir()
                     if f.suffix.lower() in SUPPORTED_IMG_EXT]

        for img_path in img_files:
            rec = {
                "split":        split,
                "stem":         img_path.stem,
                "path":         str(img_path),
                "file_size_kb": round(img_path.stat().st_size / 1024, 2),
                "corrupt":      False,
                "width":        None,
                "height":       None,
                "aspect_ratio": None,
                "too_small":    False,
                "bad_aspect":   False,
                "duplicate":    False,
                "dup_of":       None,
                "md5":          None,
            }

            # Corruption + dimension check
            try:
                img = Image.open(img_path)
                img.verify()
                img = Image.open(img_path)
                w, h = img.size
                ar   = w / h if h > 0 else 999
                rec.update({
                    "width": w, "height": h,
                    "aspect_ratio": round(ar, 3),
                    "too_small": (w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM),
                    "bad_aspect": (ar > MAX_ASPECT_RATIO
                                   or ar < 1 / MAX_ASPECT_RATIO),
                })
            except (UnidentifiedImageError, Exception):
                rec["corrupt"] = True

            # Duplicate detection via MD5
            try:
                with open(img_path, "rb") as f:
                    md5 = hashlib.md5(f.read()).hexdigest()
                rec["md5"] = md5
                if md5 in seen_hashes:
                    rec["duplicate"] = True
                    rec["dup_of"]    = seen_hashes[md5]
                else:
                    seen_hashes[md5] = str(img_path)
            except Exception:
                pass

            records.append(rec)

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — BOUNDING BOX CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def clean_bboxes(df: pd.DataFrame, class_names: dict) -> pd.DataFrame:
    """Flag annotation-level quality issues."""
    df = df.copy()
    valid = ~df["parse_error"]

    for col in ["bbox_area", "out_of_range", "zero_area",
                "too_small_bbox", "too_large_bbox",
                "unknown_class", "needs_clamp"]:
        df[col] = np.nan if col == "bbox_area" else False

    if not valid.any():
        return df

    sub    = df.loc[valid].copy()
    coords = ["x_c", "y_c", "w", "h"]
    TOL    = 0.01

    sub["bbox_area"] = sub["w"] * sub["h"]

    hard_out = (
        (sub["x_c"] - sub["w"] / 2 < -TOL) |
        (sub["x_c"] + sub["w"] / 2 > 1 + TOL) |
        (sub["y_c"] - sub["h"] / 2 < -TOL) |
        (sub["y_c"] + sub["h"] / 2 > 1 + TOL) |
        (sub[coords] < -TOL).any(axis=1) |
        (sub[coords] > 1 + TOL).any(axis=1)
    )
    soft_out = (
        (sub[coords] < 0).any(axis=1) | (sub[coords] > 1).any(axis=1)
    ) & ~hard_out

    sub["out_of_range"]   = hard_out
    sub["needs_clamp"]    = soft_out
    sub["zero_area"]      = (sub["w"] <= 0) | (sub["h"] <= 0)
    sub["too_small_bbox"] = sub["bbox_area"] < MIN_BBOX_AREA
    sub["too_large_bbox"] = sub["bbox_area"] > MAX_BBOX_AREA
    sub["unknown_class"]  = ~sub["class_id"].isin(class_names.keys())
    sub["bbox_area"]      = sub["bbox_area"].round(6)

    df.update(sub)
    return df


def apply_bbox_clamp(df: pd.DataFrame) -> pd.DataFrame:
    """Clamp slightly out-of-bounds coordinates back into [0, 1]."""
    df = df.copy()
    valid = ~df["parse_error"]
    for col in ["x_c", "y_c", "w", "h"]:
        df.loc[valid, col] = df.loc[valid, col].clip(0.0, 1.0)
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — IMAGE / LABEL PAIR CROSS-CHECK
# ══════════════════════════════════════════════════════════════════════════════

def cross_check_pairs(dataset_dir: str,
                      splits=("train", "valid", "test")) -> pd.DataFrame:
    """Find images without labels and labels without images."""
    records      = []
    dataset_path = Path(dataset_dir)

    for split in splits:
        img_dir = dataset_path / split / "images"
        lbl_dir = dataset_path / split / "labels"
        if not img_dir.exists():
            img_dir = dataset_path / "images"
            lbl_dir = dataset_path / "labels"
        if not img_dir.exists():
            continue

        img_stems = {f.stem for f in img_dir.iterdir()
                     if f.suffix.lower() in SUPPORTED_IMG_EXT}
        lbl_stems = {f.stem for f in lbl_dir.glob("*.txt")} \
                    if lbl_dir.exists() else set()

        for stem in img_stems | lbl_stems:
            records.append({
                "split":        split,
                "stem":         stem,
                "has_image":    stem in img_stems,
                "has_label":    stem in lbl_stems,
                "orphan_image": stem in img_stems and stem not in lbl_stems,
                "orphan_label": stem in lbl_stems and stem not in img_stems,
            })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — CLASS BALANCE
# ══════════════════════════════════════════════════════════════════════════════

def analyse_class_balance(label_df: pd.DataFrame,
                          class_names: dict) -> pd.DataFrame:
    """Count instances per class per split."""
    valid = label_df[
        ~label_df["parse_error"] & label_df["class_id"].notna()
    ].copy()
    valid["class_id"]   = valid["class_id"].astype(int)
    valid["class_name"] = valid["class_id"].map(class_names).fillna("Unknown")

    return (
        valid.groupby(["split", "class_id", "class_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["split", "class_id"])
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def save_plots(label_df: pd.DataFrame, img_df: pd.DataFrame,
               balance_df: pd.DataFrame, out_dir: str):
    """Generate and save all diagnostic plots."""
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="darkgrid", palette="muted")

    # 1 — Class distribution
    if not balance_df.empty:
        fig, ax = plt.subplots(figsize=(12, 5))
        splits      = balance_df["split"].unique()
        class_order = (balance_df.groupby("class_name")["count"]
                       .sum().index.tolist())
        x     = np.arange(len(class_order))
        width = 0.8 / max(len(splits), 1)

        for i, split in enumerate(splits):
            sub  = balance_df[balance_df["split"] == split].set_index("class_name")
            vals = [sub.loc[c, "count"] if c in sub.index else 0
                    for c in class_order]
            ax.bar(x + i * width, vals, width, label=split)

        ax.set_xticks(x + width * (len(splits) - 1) / 2)
        ax.set_xticklabels(class_order, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("Instance count")
        ax.set_title("Class Distribution per Split")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "class_distribution.png"), dpi=150)
        plt.close()

    # 2 — BBox area histogram
    valid_bbox = label_df[
        ~label_df["parse_error"] & label_df["bbox_area"].notna()
    ]
    if not valid_bbox.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(valid_bbox["bbox_area"], bins=80,
                color="#4e8df5", edgecolor="none")
        ax.axvline(MIN_BBOX_AREA, color="red", linestyle="--",
                   label=f"Min ({MIN_BBOX_AREA})")
        ax.set_xlabel("BBox Area (fraction of image)")
        ax.set_ylabel("Count")
        ax.set_title("Bounding Box Area Distribution")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "bbox_area_distribution.png"), dpi=150)
        plt.close()

    # 3 — Image resolution scatter
    if not img_df.empty and "width" in img_df.columns:
        sz = img_df[img_df["width"].notna()].copy()
        if not sz.empty:
            fig, ax = plt.subplots(figsize=(7, 5))
            for split in sz["split"].unique():
                sub = sz[sz["split"] == split]
                ax.scatter(sub["width"], sub["height"],
                           alpha=0.4, s=6, label=split)
            ax.set_xlabel("Width (px)")
            ax.set_ylabel("Height (px)")
            ax.set_title("Image Resolution Scatter")
            ax.legend(markerscale=4)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "image_sizes.png"), dpi=150)
            plt.close()

    # 4 — Issue summary
    issues = {
        "Parse errors":      int(label_df["parse_error"].sum()),
        "Out-of-range BBox": int(label_df.get("out_of_range",
                                 pd.Series(False)).sum()),
        "Zero-area BBox":    int(label_df.get("zero_area",
                                 pd.Series(False)).sum()),
        "Too-small BBox":    int(label_df.get("too_small_bbox",
                                 pd.Series(False)).sum()),
        "Unknown class":     int(label_df.get("unknown_class",
                                 pd.Series(False)).sum()),
        "Corrupt images":    int(img_df["corrupt"].sum())
                             if not img_df.empty else 0,
        "Duplicate images":  int(img_df["duplicate"].sum())
                             if not img_df.empty else 0,
    }
    fig, ax = plt.subplots(figsize=(10, 4))
    colours = ["#e94560" if v > 0 else "#00c896"
               for v in issues.values()]
    bars = ax.barh(list(issues.keys()), list(issues.values()),
                   color=colours, edgecolor="none")
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel("Count")
    ax.set_title("Dataset Issue Summary")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "issue_summary.png"), dpi=150)
    plt.close()

    print(f"  Plots saved → {out_dir}/")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — CLEANED DATASET EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def export_cleaned_dataset(label_df: pd.DataFrame,
                           img_df: pd.DataFrame,
                           pair_df: pd.DataFrame,
                           dataset_dir: str,
                           out_dir: str):
    """Copy only clean image-label pairs; drop bad annotation rows."""
    out_path     = Path(out_dir)
    dataset_path = Path(dataset_dir)

    bad_img_stems = set()
    if not img_df.empty:
        bad_img_stems |= set(img_df[img_df["corrupt"]]["stem"])
        bad_img_stems |= set(img_df[img_df["duplicate"]]["stem"])

    orphan_label_stems = set()
    if not pair_df.empty:
        orphan_label_stems = set(pair_df[pair_df["orphan_label"]]["stem"])

    label_df = apply_bbox_clamp(label_df)

    drop_mask = (
        label_df["parse_error"] |
        label_df.get("out_of_range",  pd.Series(False, index=label_df.index)) |
        label_df.get("zero_area",     pd.Series(False, index=label_df.index)) |
        label_df.get("unknown_class", pd.Series(False, index=label_df.index))
    )

    copied_images = copied_labels = dropped_imgs = 0
    splits = label_df["split"].dropna().unique() \
             if "split" in label_df.columns else ["train"]

    for split in splits:
        split_labels = label_df[label_df["split"] == split]
        stems        = split_labels["stem"].dropna().unique()

        img_dir_src = dataset_path / split / "images"
        lbl_dir_src = dataset_path / split / "labels"
        if not img_dir_src.exists():
            img_dir_src = dataset_path / "images"
            lbl_dir_src = dataset_path / "labels"

        img_dir_dst = out_path / split / "images"
        lbl_dir_dst = out_path / split / "labels"
        img_dir_dst.mkdir(parents=True, exist_ok=True)
        lbl_dir_dst.mkdir(parents=True, exist_ok=True)

        for stem in stems:
            if stem in bad_img_stems or stem in orphan_label_stems:
                dropped_imgs += 1
                continue

            # Locate image file
            img_src = None
            for ext in SUPPORTED_IMG_EXT:
                cand = img_dir_src / (stem + ext)
                if cand.exists():
                    img_src = cand
                    break
            if img_src is None:
                dropped_imgs += 1
                continue

            stem_annots = split_labels[
                (split_labels["stem"] == stem) & ~drop_mask
            ]
            if stem_annots.empty:
                dropped_imgs += 1
                continue

            shutil.copy2(str(img_src), str(img_dir_dst / img_src.name))
            copied_images += 1

            with open(lbl_dir_dst / (stem + ".txt"), "w") as f:
                for _, row in stem_annots.iterrows():
                    f.write(
                        f"{int(row['class_id'])} "
                        f"{row['x_c']:.6f} {row['y_c']:.6f} "
                        f"{row['w']:.6f} {row['h']:.6f}\n"
                    )
            copied_labels += 1

    # Copy data.yaml
    yaml_src = dataset_path / "data.yaml"
    if yaml_src.exists():
        shutil.copy2(str(yaml_src), str(out_path / "data.yaml"))

    print(f"\n  Cleaned dataset → {out_dir}")
    print(f"  Images  copied  : {copied_images:,}")
    print(f"  Labels  written : {copied_labels:,}")
    print(f"  Images  dropped : {dropped_imgs:,}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — TEXT REPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_report(label_df, img_df, pair_df,
                    balance_df, class_names, out_path):
    total_annots   = len(label_df)
    parse_errors   = int(label_df["parse_error"].sum())
    out_of_range   = int(label_df.get("out_of_range",
                         pd.Series(False)).sum())
    zero_area      = int(label_df.get("zero_area",
                         pd.Series(False)).sum())
    too_small_bbox = int(label_df.get("too_small_bbox",
                         pd.Series(False)).sum())
    unknown_cls    = int(label_df.get("unknown_class",
                         pd.Series(False)).sum())
    needs_clamp    = int(label_df.get("needs_clamp",
                         pd.Series(False)).sum())

    total_imgs  = len(img_df)
    corrupt     = int(img_df["corrupt"].sum())    if not img_df.empty else 0
    duplicates  = int(img_df["duplicate"].sum())  if not img_df.empty else 0
    too_small_i = int(img_df["too_small"].sum())  if not img_df.empty else 0
    bad_aspect  = int(img_df["bad_aspect"].sum()) if not img_df.empty else 0

    orphan_imgs = int(pair_df["orphan_image"].sum()) \
                  if not pair_df.empty else 0
    orphan_lbls = int(pair_df["orphan_label"].sum()) \
                  if not pair_df.empty else 0

    clean_annots = (total_annots
                    - parse_errors - out_of_range
                    - zero_area - unknown_cls)

    lines = [
        "=" * 68,
        "  PPE DATASET CLEANING REPORT",
        "  MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT",
        f"  Generated : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
        "=" * 68, "",
        "── ANNOTATION SUMMARY ──────────────────────────────────────────",
        f"  Total rows parsed        : {total_annots:>8,}",
        f"  Parse errors             : {parse_errors:>8,}",
        f"  Out-of-range coordinates : {out_of_range:>8,}",
        f"  Zero-area boxes          : {zero_area:>8,}",
        f"  Too-small boxes          : {too_small_bbox:>8,}  (< {MIN_BBOX_AREA})",
        f"  Unknown class IDs        : {unknown_cls:>8,}",
        f"  Clampable (auto-fixed)   : {needs_clamp:>8,}",
        f"  Clean annotations        : {clean_annots:>8,}", "",
        "── IMAGE SUMMARY ───────────────────────────────────────────────",
        f"  Total images checked     : {total_imgs:>8,}",
        f"  Corrupt / unreadable     : {corrupt:>8,}",
        f"  Exact duplicates (MD5)   : {duplicates:>8,}",
        f"  Too small (< {MIN_IMAGE_DIM}px)       : {too_small_i:>8,}",
        f"  Bad aspect ratio (> {MAX_ASPECT_RATIO}:1) : {bad_aspect:>8,}", "",
        "── PAIR INTEGRITY ──────────────────────────────────────────────",
        f"  Orphan images (no label) : {orphan_imgs:>8,}",
        f"  Orphan labels (no image) : {orphan_lbls:>8,}", "",
        "── CLASS DISTRIBUTION ──────────────────────────────────────────",
    ]

    if not balance_df.empty:
        for split in balance_df["split"].unique():
            lines.append(f"\n  Split: {split}")
            lines.append(f"  {'ID':<4} {'Class':<28} {'Count':>7}  {'%':>6}")
            lines.append("  " + "─" * 46)
            sub         = balance_df[balance_df["split"] == split]
            total_split = sub["count"].sum()
            for _, row in sub.iterrows():
                pct = row["count"] / total_split * 100 if total_split else 0
                lines.append(
                    f"  {int(row['class_id']):<4} {row['class_name']:<28}"
                    f" {int(row['count']):>7,}  {pct:5.1f}%"
                )
            lines.append(f"  {'TOTAL':<33} {total_split:>7,}")

    lines += ["", "── RECOMMENDATIONS ─────────────────────────────────────────────"]

    issues_found = False
    if duplicates > 0:
        lines.append(f"  ✘  Remove {duplicates} duplicate images before training.")
        issues_found = True
    if corrupt > 0:
        lines.append(f"  ✘  {corrupt} corrupt images — investigate or delete.")
        issues_found = True
    if orphan_lbls > 0:
        lines.append(f"  ✘  {orphan_lbls} label files have no matching image.")
        issues_found = True
    if out_of_range > 0:
        lines.append(f"  ✘  {out_of_range} out-of-range bboxes — likely tool errors.")
        issues_found = True
    if unknown_cls > 0:
        lines.append(f"  ✘  {unknown_cls} unknown class IDs — update data.yaml?")
        issues_found = True
    if not balance_df.empty:
        counts = balance_df.groupby("class_id")["count"].sum()
        ratio  = counts.max() / (counts.min() + 1e-9)
        if ratio > 5:
            lines.append(
                f"  ⚠  Class imbalance {ratio:.1f}x — augment minority classes "
                f"or use weighted loss.")
            issues_found = True
    if not issues_found:
        lines.append("  ✔  Dataset looks clean. No critical issues found.")

    lines += ["", "=" * 68, ""]

    with open(out_path, "w") as f:
        f.write("\n".join(lines))

    print(f"  Report saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(dataset_dir, splits, class_names,
                 report_only, out_dir):

    print("\n" + "═" * 68)
    print("  PPE Dataset Cleaning Pipeline")
    print("  MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT")
    print("═" * 68)
    print(f"\n  Dataset  : {dataset_dir}")
    print(f"  Splits   : {splits}")
    print(f"  Mode     : {'Report only' if report_only else 'Full clean + export'}\n")

    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("  [1/6] Loading annotation files …")
    label_df = load_all_labels(dataset_dir, splits)
    n_labels = len(label_df)
    print(f"        {n_labels:,} annotation rows loaded.")

    print("  [2/6] Validating images …")
    img_df = validate_images(dataset_dir, splits)
    print(f"        {len(img_df):,} images checked.")

    print("  [3/6] Cross-checking image-label pairs …")
    pair_df = cross_check_pairs(dataset_dir, splits)

    print("  [4/6] Cleaning bounding boxes …")
    if not label_df.empty:
        label_df = clean_bboxes(label_df, class_names)

    print("  [5/6] Analysing class balance …")
    balance_df = (analyse_class_balance(label_df, class_names)
                  if not label_df.empty else pd.DataFrame())

    print("  [6/6] Generating diagnostic plots …")
    plot_dir = os.path.join(LOG_DIR, f"plots_{ts}")
    save_plots(label_df, img_df, balance_df, plot_dir)

    # Save raw CSVs
    label_df.to_csv(os.path.join(LOG_DIR, f"annotations_{ts}.csv"),   index=False)
    img_df.to_csv(os.path.join(LOG_DIR, f"images_{ts}.csv"),          index=False)
    pair_df.to_csv(os.path.join(LOG_DIR, f"pairs_{ts}.csv"),          index=False)
    balance_df.to_csv(os.path.join(LOG_DIR, f"balance_{ts}.csv"),     index=False)
    print(f"  Raw CSVs saved → {LOG_DIR}/")

    # Generate report
    report_path = os.path.join(LOG_DIR, f"cleaning_report_{ts}.txt")
    generate_report(label_df, img_df, pair_df,
                    balance_df, class_names, report_path)

    # Export cleaned dataset
    if not report_only and not label_df.empty:
        print(f"\n  Exporting cleaned dataset → {out_dir} …")
        export_cleaned_dataset(label_df, img_df, pair_df,
                               dataset_dir=dataset_dir,
                               out_dir=out_dir)

    # Console summary
    print("\n" + "─" * 50)
    print(f"  Total annotations  : {n_labels:,}")
    print(f"  Parse errors       : {int(label_df['parse_error'].sum()) if not label_df.empty else 0:,}")
    print(f"  Total images       : {len(img_df):,}")
    print(f"  Corrupt images     : {int(img_df['corrupt'].sum()) if not img_df.empty else 0:,}")
    print(f"  Duplicate images   : {int(img_df['duplicate'].sum()) if not img_df.empty else 0:,}")
    print(f"  Orphan labels      : {int(pair_df['orphan_label'].sum()) if not pair_df.empty else 0:,}")
    print("─" * 50)
    print(f"  Report → {report_path}")
    print(f"  Plots  → {plot_dir}/")
    if not report_only:
        print(f"  Clean  → {out_dir}/")
    print("═" * 68 + "\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="PPE Dataset Cleaning Pipeline — JKUAT Final Year Project"
    )
    p.add_argument("--dataset_dir", default="dataset",
                   help="Root dataset folder")
    p.add_argument("--splits", nargs="+",
                   default=["train", "valid", "test"])
    p.add_argument("--out_dir", default=CLEANED_DIR)
    p.add_argument("--report_only", action="store_true",
                   help="Analyse only — do not copy files")
    p.add_argument("--nc", default=6, type=int,
                   help="Number of classes (must match data.yaml)")
    return p.parse_args()


if __name__ == "__main__":
    args        = parse_args()
    class_names = {i: DEFAULT_CLASS_NAMES.get(i, f"class_{i}")
                   for i in range(args.nc)}
    run_pipeline(
        dataset_dir = args.dataset_dir,
        splits      = args.splits,
        class_names = class_names,
        report_only = args.report_only,
        out_dir     = args.out_dir,
    )
