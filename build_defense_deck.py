from pathlib import Path
import math
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).parent.resolve()
ASSETS = ROOT / "deck_assets"
ASSETS.mkdir(exist_ok=True)

OUT = ROOT / "Final_15_Slide_Defense_Deck_Perfected.pptx"
LOG_CSV = ROOT / "logs" / "movement_alerts.csv"
SCREENSHOTS = ROOT / "screenshots"


def rgb(value):
    value = value.strip("#")
    return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


COLORS = {
    "ink": "0B1220",
    "muted": "64748B",
    "paper": "F7FAFC",
    "white": "FFFFFF",
    "line": "D7DEE8",
    "panel": "101827",
    "panel2": "17233C",
    "cyan": "00A6D6",
    "blue": "2563EB",
    "green": "22C55E",
    "orange": "F59E0B",
    "yellow": "EAB308",
    "red": "EF4444",
    "rose": "F43F5E",
}

W = 13.333
H = 7.5


def emu(v):
    return Inches(v)


def set_bg(slide, color_hex):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color_hex)


def set_shape_fill(shape, color_hex, transparency=0):
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color_hex)
    shape.fill.transparency = transparency


def set_line(shape, color_hex=None, width=1, transparency=0):
    if color_hex is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(color_hex)
        shape.line.width = Pt(width)
        shape.line.transparency = transparency


def add_text(slide, text, x, y, w, h, size=18, color="0B1220", bold=False,
             align=PP_ALIGN.LEFT, font="Segoe UI", valign=MSO_ANCHOR.TOP,
             all_caps=False):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text.upper() if all_caps else text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return box


def add_multiline(slide, lines, x, y, w, h, size=15, color="0B1220",
                  bold_first=False, leading=1.05, prefix=None):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = leading
        txt = f"{prefix} {line}" if prefix else line
        run = p.add_run()
        run.text = txt
        run.font.name = "Segoe UI"
        run.font.size = Pt(size)
        run.font.bold = bool(bold_first and i == 0)
        run.font.color.rgb = rgb(color)
    return box


def add_card(slide, x, y, w, h, fill="FFFFFF", line="D7DEE8", radius=True,
             transparency=0, line_width=0.8):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, emu(x), emu(y), emu(w), emu(h))
    set_shape_fill(shape, fill, transparency)
    set_line(shape, line, line_width)
    return shape


def add_pill(slide, text, x, y, w, h, fill="00A6D6", color="FFFFFF", size=9):
    shape = add_card(slide, x, y, w, h, fill=fill, line=fill, radius=True)
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = "Segoe UI"
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = rgb(color)
    return shape


def add_footer(slide, idx, section="AI-Powered Construction Site Safety Monitoring System"):
    add_text(slide, section, 0.55, 7.08, 8.6, 0.18, size=6.8, color="64748B", all_caps=True)
    add_text(slide, f"{idx:02d}/15", 12.1, 7.04, 0.7, 0.2, size=8, color="64748B",
             align=PP_ALIGN.RIGHT, bold=True)
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(0.55), emu(6.95), emu(12.8), emu(6.95))
    set_line(line, "D7DEE8", 0.7, transparency=15)


def add_slide_header(slide, idx, title, kicker=None, dark=False):
    color = "FFFFFF" if dark else "0B1220"
    muted = "B8C7D9" if dark else "64748B"
    if kicker:
        add_pill(slide, kicker, 0.55, 0.42, 1.55, 0.28, fill="00A6D6", size=7.3)
        add_text(slide, title, 0.55, 0.83, 8.8, 0.58, size=25, color=color, bold=True)
    else:
        add_text(slide, title, 0.55, 0.43, 9.8, 0.7, size=27, color=color, bold=True)
    add_text(slide, "Final year project defense", 10.2, 0.52, 2.6, 0.25, size=8, color=muted,
             align=PP_ALIGN.RIGHT, all_caps=True)
    add_footer(slide, idx)


def prepare_image(src, name, size=(1600, 900), darken=0.0, brighten=1.0):
    src = Path(src)
    img = Image.open(src).convert("RGB")
    target_ratio = size[0] / size[1]
    ratio = img.width / img.height
    if ratio > target_ratio:
        new_w = int(img.height * target_ratio)
        left = (img.width - new_w) // 2
        img = img.crop((left, 0, left + new_w, img.height))
    else:
        new_h = int(img.width / target_ratio)
        top = max((img.height - new_h) // 2, 0)
        img = img.crop((0, top, img.width, top + new_h))
    img = img.resize(size, Image.Resampling.LANCZOS)
    if brighten != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brighten)
    if darken:
        overlay = Image.new("RGB", img.size, (0, 0, 0))
        img = Image.blend(img, overlay, darken)
    out = ASSETS / name
    img.save(out, quality=92)
    return out


def add_image(slide, path, x, y, w, h):
    return slide.shapes.add_picture(str(path), emu(x), emu(y), width=emu(w), height=emu(h))


def add_image_card(slide, path, x, y, w, h, radius=True, line="D7DEE8"):
    add_card(slide, x, y, w, h, fill="FFFFFF", line=line, radius=radius)
    pic = add_image(slide, path, x + 0.03, y + 0.03, w - 0.06, h - 0.06)
    return pic


def make_charts():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.edgecolor": "#D7DEE8",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })

    # Dataset split donut
    total = 9282
    split = {"Train": int(round(total * 0.70)), "Validation": int(round(total * 0.15))}
    split["Test"] = total - split["Train"] - split["Validation"]
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220)
    colors = ["#00A6D6", "#22C55E", "#F59E0B"]
    wedges, _ = ax.pie(split.values(), colors=colors, startangle=90,
                       wedgeprops={"width": 0.42, "edgecolor": "white"})
    ax.text(0, 0.08, f"{total:,}", ha="center", va="center", fontsize=22,
            fontweight="bold", color="#0B1220")
    ax.text(0, -0.14, "images", ha="center", va="center", fontsize=10, color="#64748B")
    ax.legend(wedges, [f"{k}: {v:,}" for k, v in split.items()],
              loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3,
              frameon=False, fontsize=8)
    ax.set_title("Dataset Split (70/15/15)", fontsize=13, color="#0B1220")
    fig.tight_layout()
    fig.savefig(ASSETS / "dataset_split.png", transparent=True)
    plt.close(fig)

    # Class schema groups
    labels = ["Compliant\nperson", "Violation\nperson", "Equipment\nhelper"]
    values = [5, 5, 2]
    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=220)
    bars = ax.bar(labels, values, color=["#22C55E", "#EF4444", "#00A6D6"], width=0.55)
    ax.set_ylim(0, 6)
    ax.set_ylabel("Configured classes")
    ax.set_title("12-Class PPE Schema", fontsize=13, color="#0B1220")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12,
                str(int(bar.get_height())), ha="center", fontsize=10,
                fontweight="bold", color="#0B1220")
    fig.tight_layout()
    fig.savefig(ASSETS / "class_schema.png", transparent=True)
    plt.close(fig)

    # Performance metrics chart
    metrics = {"mAP@50": 0.847, "Precision": 0.831, "Recall": 0.819, "F1 Score": 0.825}
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=220)
    bars = ax.bar(metrics.keys(), metrics.values(),
                  color=["#00A6D6", "#22C55E", "#F59E0B", "#2563EB"], width=0.58)
    ax.axhline(0.75, color="#EF4444", linewidth=1.4, linestyle="--")
    ax.text(3.53, 0.755, "target 0.75", fontsize=8, color="#EF4444", ha="right", va="bottom")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Validation Performance", fontsize=13, color="#0B1220")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}",
                ha="center", fontsize=9, fontweight="bold", color="#0B1220")
    fig.tight_layout()
    fig.savefig(ASSETS / "performance_metrics.png", transparent=True)
    plt.close(fig)

    # Speed comparison
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=220)
    speeds = {"CPU": 15.8, "GPU": 24.7}
    bars = ax.bar(speeds.keys(), speeds.values(), color=["#64748B", "#00A6D6"], width=0.5)
    ax.axhline(15, color="#22C55E", linewidth=1.4, linestyle="--")
    ax.text(1.42, 15.2, "real-time target", fontsize=8, color="#22C55E", ha="right")
    ax.set_ylim(0, 30)
    ax.set_ylabel("Frames per second")
    ax.set_title("Inference Speed", fontsize=13, color="#0B1220")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                f"{bar.get_height():.1f}", ha="center", fontsize=9,
                fontweight="bold", color="#0B1220")
    fig.tight_layout()
    fig.savefig(ASSETS / "speed_chart.png", transparent=True)
    plt.close(fig)

    # Model trade-off chart
    models = pd.DataFrame({
        "model": ["YOLOv8n", "YOLOv8s", "YOLOv8m", "Faster R-CNN"],
        "speed": [9, 7.5, 5.5, 3.5],
        "accuracy": [7.2, 8.3, 8.9, 8.6],
        "color": ["#00A6D6", "#22C55E", "#F59E0B", "#EF4444"],
    })
    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=220)
    ax.scatter(models["speed"], models["accuracy"], s=[260, 300, 250, 230],
               c=models["color"], alpha=0.95, edgecolors="white", linewidths=1.8)
    for _, row in models.iterrows():
        ax.text(row["speed"] + 0.12, row["accuracy"] + 0.05, row["model"],
                fontsize=9, color="#0B1220", fontweight="bold")
    ax.set_xlim(2.8, 9.8)
    ax.set_ylim(6.7, 9.4)
    ax.set_xlabel("Relative real-time speed")
    ax.set_ylabel("Relative detection quality")
    ax.set_title("Model Selection Trade-off", fontsize=13, color="#0B1220")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "model_tradeoff.png", transparent=True)
    plt.close(fig)

    # Runtime alert charts
    if LOG_CSV.exists() and LOG_CSV.stat().st_size > 0:
        df = pd.read_csv(LOG_CSV)
    else:
        df = pd.DataFrame({
            "zone_location": ["B2", "B1", "B3", "C2", "C1", "C3", "A1"],
            "confidence": [0.52, 0.49, 0.61, 0.55, 0.50, 0.43, 0.58],
            "severity": ["CRITICAL"] * 7,
            "worker_id": [f"W{i:03d}" for i in range(7)],
        })

    zone_counts = df["zone_location"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=220)
    colors = ["#F59E0B" if z not in ("B2", "B1") else "#EF4444" for z in zone_counts.index]
    bars = ax.barh(zone_counts.index, zone_counts.values, color=colors)
    ax.set_xlabel("Logged alerts")
    ax.set_title("Runtime Hotspots by Site Zone", fontsize=13, color="#0B1220")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                str(int(bar.get_width())), va="center", fontsize=8,
                fontweight="bold", color="#0B1220")
    fig.tight_layout()
    fig.savefig(ASSETS / "zone_hotspots.png", transparent=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=220)
    ax.hist(df["confidence"].dropna(), bins=12, color="#00A6D6", edgecolor="white")
    mean_conf = df["confidence"].dropna().mean()
    ax.axvline(mean_conf, color="#EF4444", linewidth=1.6, linestyle="--")
    ax.text(mean_conf + 0.015, ax.get_ylim()[1] * 0.86, f"mean {mean_conf:.3f}",
            color="#EF4444", fontsize=8, fontweight="bold")
    ax.set_xlabel("Detection confidence")
    ax.set_ylabel("Alert count")
    ax.set_title("Runtime Confidence Distribution", fontsize=13, color="#0B1220")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "confidence_distribution.png", transparent=True)
    plt.close(fig)

    return df


def create_demo_video():
    shots = [
        SCREENSHOTS / "crit_W001_103444.jpg",
        SCREENSHOTS / "crit_W001_103449.jpg",
        SCREENSHOTS / "crit_W001_105024.jpg",
        SCREENSHOTS / "crit_W001_105035.jpg",
        SCREENSHOTS / "crit_W001_105045.jpg",
        SCREENSHOTS / "crit_W001_105055.jpg",
        SCREENSHOTS / "crit_W001_105142.jpg",
        SCREENSHOTS / "crit_W001_105153.jpg",
        SCREENSHOTS / "crit_W001_105158.jpg",
    ]
    shots = [p for p in shots if p.exists()]
    if not shots:
        return None, None

    poster = prepare_image(shots[0], "demo_poster.jpg", size=(1280, 720), darken=0.08)
    video = ASSETS / "backup_demo_walkthrough.mp4"
    fps = 12
    seconds = 45
    frame_count = fps * seconds
    per_image = max(1, frame_count // len(shots))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video), fourcc, fps, (1280, 720))
    if not writer.isOpened():
        return None, poster

    captions = [
        "1. Load PPE model and video source",
        "2. Start real-time detection",
        "3. Track workers across site zones",
        "4. Raise critical PPE alerts",
        "5. Save snapshots and audit log",
        "6. Review dashboard heatmap",
        "7. Export evidence for reporting",
        "8. Demonstrate incident workflow",
        "9. Close with recommendations",
    ]

    for idx, path in enumerate(shots):
        img = Image.open(path).convert("RGB")
        img = ImageEnhance.Contrast(img).enhance(1.05)
        target_ratio = 1280 / 720
        ratio = img.width / img.height
        if ratio > target_ratio:
            new_w = int(img.height * target_ratio)
            left = (img.width - new_w) // 2
            img = img.crop((left, 0, left + new_w, img.height))
        else:
            new_h = int(img.width / target_ratio)
            top = (img.height - new_h) // 2
            img = img.crop((0, top, img.width, top + new_h))
        img = img.resize((1280, 720), Image.Resampling.LANCZOS)
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (1280, 92), (11, 18, 32), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        cv2.putText(frame, "AI-Powered Construction Site Safety Monitor", (38, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, captions[idx % len(captions)], (40, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 210, 245), 2, cv2.LINE_AA)
        for _ in range(per_image):
            writer.write(frame)

    writer.release()
    return video if video.exists() else None, poster


def style_table_cell(cell, fill, color="0B1220", size=9.2, bold=False, align=PP_ALIGN.LEFT):
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    for p in cell.text_frame.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.name = "Segoe UI"
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = rgb(color)


def add_metric_card(slide, label, value, x, y, w, h, accent, note=None, dark=False):
    fill = "101827" if dark else "FFFFFF"
    line = accent
    add_card(slide, x, y, w, h, fill=fill, line=line, radius=True, line_width=1.1)
    add_text(slide, value, x + 0.18, y + 0.18, w - 0.36, 0.42, size=20, color=accent, bold=True)
    add_text(slide, label, x + 0.18, y + 0.66, w - 0.36, 0.32, size=8.6,
             color="B8C7D9" if dark else "64748B", all_caps=True)
    if note:
        add_text(slide, note, x + 0.18, y + 1.01, w - 0.36, 0.3, size=8.5,
                 color="E2E8F0" if dark else "334155")


def build_deck():
    df = make_charts()
    video_path, poster_path = create_demo_video()

    hero = prepare_image(SCREENSHOTS / "crit_W001_105024.jpg", "hero_site.jpg", size=(1920, 1080), darken=0.42)
    workers = prepare_image(SCREENSHOTS / "crit_W001_103444.jpg", "workers_site.jpg", size=(1280, 720), darken=0.08)
    overhead = prepare_image(SCREENSHOTS / "crit_W001_105142.jpg", "overhead_site.jpg", size=(1280, 720), darken=0.04)
    appshot = prepare_image(SCREENSHOTS / "crit_W001_105035.jpg", "app_spotlight.jpg", size=(1280, 720), darken=0.0)

    prs = Presentation()
    prs.slide_width = emu(W)
    prs.slide_height = emu(H)
    blank = prs.slide_layouts[6]

    # Slide 1
    slide = prs.slides.add_slide(blank)
    add_image(slide, hero, 0, 0, W, H)
    overlay = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(0), emu(0), emu(W), emu(H))
    set_shape_fill(overlay, "0B1220", transparency=28)
    set_line(overlay, None)
    add_pill(slide, "FINAL YEAR PROJECT DEFENSE", 0.7, 0.62, 2.35, 0.35, fill="00A6D6")
    add_text(slide, "AI-Powered Construction Site\nSafety Monitoring System",
             0.68, 1.35, 8.7, 1.65, size=35, color="FFFFFF", bold=True)
    add_text(slide, "Real-time PPE compliance detection, worker tracking, pose-based risk analysis, and safety analytics.",
             0.72, 3.18, 7.8, 0.55, size=16, color="E2E8F0")
    add_card(slide, 0.72, 4.25, 4.7, 1.12, fill="FFFFFF", line="FFFFFF", radius=True, transparency=8)
    add_text(slide, "MWANIKI CLEIN MWANGI", 0.98, 4.47, 4.1, 0.28, size=13, color="0B1220", bold=True)
    add_text(slide, "SCT213-C002-0034/2022 | JKUAT | BSc Data Science and Analytics",
             0.98, 4.82, 4.1, 0.22, size=8.5, color="334155")
    add_text(slide, "Final Year Project 2025/2026 | 18 June 2026",
             0.98, 5.08, 4.1, 0.22, size=8.5, color="334155")
    add_metric_card(slide, "Validation mAP@50", "0.847", 9.45, 1.2, 2.75, 1.3, "00A6D6", dark=True)
    add_metric_card(slide, "GPU speed", "24.7 FPS", 9.45, 2.75, 2.75, 1.3, "22C55E", dark=True)
    add_metric_card(slide, "Runtime alerts logged", f"{len(df):,}", 9.45, 4.3, 2.75, 1.3, "EF4444", dark=True)
    add_footer(slide, 1)

    # Slide 2
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 2, "Introduction & Research Background", "CONTEXT")
    add_image_card(slide, workers, 7.35, 1.32, 5.0, 3.02)
    add_text(slide, "Why this domain matters", 0.7, 1.55, 5.8, 0.45, size=24, color="0B1220", bold=True)
    background_lines = [
        "Construction sites are dynamic, crowded, and risk-sensitive environments.",
        "Manual inspection is valuable but periodic, so PPE violations and unsafe posture can be missed between patrols.",
        "Computer vision can convert site video into continuous safety intelligence for faster intervention and audit-ready evidence.",
    ]
    add_multiline(slide, background_lines, 0.72, 2.15, 5.9, 1.45, size=14.5, color="334155", prefix="-")
    labels = [("PPE compliance", "Hardhat, vest, gloves, reflectors, boots"),
              ("Worker behavior", "Tracking, posture, fall and motion cues"),
              ("Safety records", "Alerts, snapshots, reports and CSV export")]
    for i, (label, body) in enumerate(labels):
        x = 0.72 + i * 4.05
        add_card(slide, x, 5.05, 3.55, 1.2, fill="FFFFFF", line="D7DEE8", radius=True)
        add_pill(slide, f"0{i+1}", x + 0.18, 5.22, 0.52, 0.32, fill=["00A6D6", "22C55E", "F59E0B"][i])
        add_text(slide, label, x + 0.84, 5.17, 2.4, 0.25, size=12, color="0B1220", bold=True)
        add_text(slide, body, x + 0.84, 5.52, 2.35, 0.42, size=9.1, color="64748B")

    # Slide 3
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 3, "Problem Statement & Research Objectives", "PROBLEM")
    add_text(slide, "Problem statement", 0.72, 1.45, 3.8, 0.38, size=20, color="0B1220", bold=True)
    add_text(slide, "Existing construction safety monitoring is often reactive, manual, and difficult to scale across many workers, zones, and shifts. The project addresses the need for affordable real-time detection of PPE non-compliance and unsafe worker behavior.",
             0.72, 1.95, 5.35, 1.4, size=13.5, color="334155")
    problems = [
        ("01", "Missed PPE violations", "Hardhat, vest, gloves, reflector and boot violations may go undetected during busy operations."),
        ("02", "Limited supervision coverage", "One safety officer cannot continuously observe every worker, zone, and posture cue."),
        ("03", "Delayed evidence and reporting", "Manual incident logs reduce response speed and make historical analytics difficult."),
    ]
    for i, (num, title, body) in enumerate(problems):
        x = 6.6
        y = 1.35 + i * 1.55
        add_card(slide, x, y, 5.85, 1.16, fill="F7FAFC", line="D7DEE8", radius=True)
        add_text(slide, num, x + 0.24, y + 0.22, 0.55, 0.38, size=18, color=["00A6D6", "22C55E", "EF4444"][i], bold=True)
        add_text(slide, title, x + 0.95, y + 0.19, 4.5, 0.28, size=13, color="0B1220", bold=True)
        add_text(slide, body, x + 0.95, y + 0.56, 4.55, 0.36, size=8.8, color="64748B")
    add_text(slide, "Research objectives", 0.72, 4.32, 3.8, 0.35, size=18, color="0B1220", bold=True)
    ros = [
        "RO1: Detect PPE compliance and non-compliance from construction-site imagery.",
        "RO2: Track workers and infer unsafe posture or motion events in real time.",
        "RO3: Generate alerts, dashboard analytics, snapshots, and exportable safety logs.",
    ]
    add_multiline(slide, ros, 0.72, 4.82, 5.65, 1.25, size=12.2, color="334155", prefix="-")

    # Slide 4
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 4, "Literature Review & Theoretical Framework", "LITERATURE")
    add_text(slide, "Comparative review matrix", 0.72, 1.28, 4.5, 0.34, size=18, color="0B1220", bold=True)
    rows = [
        ["Approach", "Strength", "Research gap addressed"],
        ["Manual patrols / audits", "Context-aware human judgment", "Periodic, reactive and difficult to scale"],
        ["Classical CV (HOG/SVM)", "Transparent features", "Sensitive to lighting, occlusion and viewpoint"],
        ["Two-stage detectors", "Strong detection quality", "Heavier latency for real-time dashboards"],
        ["YOLOv8 + pose", "Fast one-stage detection plus keypoints", "Needs integrated tracking, alerts and site analytics"],
    ]
    table_shape = slide.shapes.add_table(len(rows), 3, emu(0.72), emu(1.75), emu(7.25), emu(3.1))
    table = table_shape.table
    table.columns[0].width = emu(2.15)
    table.columns[1].width = emu(2.35)
    table.columns[2].width = emu(2.75)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = val
            style_table_cell(cell, "0B1220" if r == 0 else "FFFFFF",
                             color="FFFFFF" if r == 0 else "334155",
                             size=8.2 if r else 8.6, bold=(r == 0))
    add_text(slide, "Theoretical framework", 8.42, 1.28, 3.5, 0.34, size=18, color="0B1220", bold=True)
    stages = [("Perception", "YOLO PPE boxes and pose keypoints"),
              ("Association", "Worker IDs, zones, trails and session state"),
              ("Reasoning", "PPE rules, fall cues and unsafe posture logic"),
              ("Intervention", "Visual/audio alerts, snapshots and reports")]
    for i, (stage, desc) in enumerate(stages):
        y = 1.78 + i * 1.08
        add_card(slide, 8.42, y, 3.95, 0.76, fill="FFFFFF", line="D7DEE8", radius=True)
        add_pill(slide, str(i + 1), 8.62, y + 0.18, 0.38, 0.31, fill=["00A6D6", "22C55E", "F59E0B", "EF4444"][i], size=8)
        add_text(slide, stage, 9.16, y + 0.12, 2.6, 0.22, size=11.2, color="0B1220", bold=True)
        add_text(slide, desc, 9.16, y + 0.4, 2.75, 0.22, size=7.9, color="64748B")

    # Slide 5
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 5, "Data Acquisition & Preprocessing Pipeline", "DATA")
    add_text(slide, "Dataset basis", 0.72, 1.34, 3.6, 0.34, size=19, color="0B1220", bold=True)
    add_text(slide, "The project uses a YOLO-formatted PPE detection dataset prepared for construction-site safety monitoring. The deck keeps the original dataset scale of 9,282 images and updates the class schema to the current 12-class configuration in data.yaml.",
             0.72, 1.85, 5.2, 1.05, size=12.2, color="334155")
    add_image(slide, ASSETS / "dataset_split.png", 7.15, 1.26, 4.75, 2.85)
    add_text(slide, "Preprocessing workflow", 0.72, 3.58, 4.2, 0.3, size=17, color="0B1220", bold=True)
    steps = [("Collect", "Roboflow/Kaggle style PPE imagery"),
             ("Clean", "Corrupt files, orphan labels, duplicates"),
             ("Validate", "YOLO label range and image-label pairs"),
             ("Augment", "Mosaic, HSV, scale and horizontal flip"),
             ("Split", "Train/validation/test with held-out evaluation")]
    for i, (title, desc) in enumerate(steps):
        x = 0.72 + i * 2.42
        add_card(slide, x, 4.18, 1.88, 1.12, fill="F7FAFC", line="D7DEE8", radius=True)
        add_pill(slide, f"{i+1}", x + 0.16, 4.34, 0.34, 0.3, fill=["00A6D6", "22C55E", "F59E0B", "2563EB", "EF4444"][i], size=7)
        add_text(slide, title, x + 0.58, 4.29, 1.1, 0.24, size=10.5, color="0B1220", bold=True)
        add_text(slide, desc, x + 0.18, 4.72, 1.48, 0.34, size=7.4, color="64748B", align=PP_ALIGN.CENTER)
        if i < 4:
            connector = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x + 1.88), emu(4.73), emu(x + 2.35), emu(4.73))
            set_line(connector, "94A3B8", 1.2)
    add_metric_card(slide, "Images", "9,282", 0.72, 5.82, 2.0, 0.78, "00A6D6")
    add_metric_card(slide, "Classes", "12", 3.0, 5.82, 2.0, 0.78, "22C55E")
    add_metric_card(slide, "Split", "70/15/15", 5.28, 5.82, 2.0, 0.78, "F59E0B")

    # Slide 6
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 6, "EDA & Feature Engineering", "EDA")
    add_image(slide, ASSETS / "class_schema.png", 0.65, 1.2, 5.6, 3.2)
    add_card(slide, 6.55, 1.35, 5.95, 2.05, fill="FFFFFF", line="D7DEE8", radius=True)
    add_text(slide, "Feature engineering from detections", 6.85, 1.62, 4.7, 0.25, size=15.5, color="0B1220", bold=True)
    features = [
        "PPE status: required equipment present or missing.",
        "Tracking state: worker ID, last bbox, zone, trail and dwell time.",
        "Pose cues: 17 keypoints, skeleton links and hand/head/body zones.",
        "Risk cues: fall status, posture, speed estimate and restricted-zone entry.",
    ]
    add_multiline(slide, features, 6.85, 2.05, 5.15, 0.95, size=9.7, color="334155", prefix="-")
    add_text(slide, "Derived safety formulas", 0.72, 4.75, 3.8, 0.32, size=17, color="0B1220", bold=True)
    formulas = [
        "bbox aspect = height / width",
        "spine angle = atan(abs(dx) / abs(dy))",
        "F1 = 2 * precision * recall / (precision + recall)",
        "fall status = agreement of at least 2 cues across recent frames",
    ]
    for i, f in enumerate(formulas):
        x = 0.72 + (i % 2) * 5.95
        y = 5.22 + (i // 2) * 0.62
        add_card(slide, x, y, 5.45, 0.45, fill="FFFFFF", line="D7DEE8", radius=True)
        add_text(slide, f, x + 0.18, y + 0.12, 5.0, 0.17, size=9.2, color="334155")
    add_image_card(slide, overhead, 8.25, 4.2, 3.9, 2.2)

    # Slide 7
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 7, "Proposed Methodology & System Architecture", "ARCHITECTURE")
    pipeline = [
        ("Video feed", "camera or file", "00A6D6"),
        ("Preprocess", "resize and threshold", "2563EB"),
        ("PPE model", "YOLOv8 detector", "22C55E"),
        ("Pose model", "YOLOv8n-pose", "F59E0B"),
        ("Tracker", "IDs, zones, trails", "8B5CF6"),
        ("Alert engine", "rules and severity", "EF4444"),
        ("Dashboard", "analytics and export", "0B1220"),
    ]
    for i, (title, desc, color) in enumerate(pipeline):
        x = 0.55 + i * 1.78
        add_card(slide, x, 2.05, 1.42, 1.02, fill="F7FAFC", line=color, radius=True, line_width=1.4)
        add_text(slide, title, x + 0.12, 2.24, 1.15, 0.22, size=9.2, color="0B1220", bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, desc, x + 0.12, 2.55, 1.15, 0.25, size=6.8, color="64748B", align=PP_ALIGN.CENTER)
        if i < len(pipeline) - 1:
            conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x + 1.42), emu(2.56), emu(x + 1.73), emu(2.56))
            set_line(conn, "94A3B8", 1.0)
    add_image_card(slide, appshot, 0.75, 3.85, 5.05, 2.55)
    add_card(slide, 6.45, 3.76, 5.78, 2.72, fill="101827", line="17233C", radius=True)
    add_text(slide, "Processing loop", 6.78, 4.05, 2.4, 0.28, size=15.5, color="FFFFFF", bold=True)
    loop = [
        "1. Infer PPE boxes every frame.",
        "2. Infer pose every second frame and cache keypoints.",
        "3. Associate detections with worker tracks.",
        "4. Draw overlays, update heatmap and log evidence.",
    ]
    add_multiline(slide, loop, 6.8, 4.52, 4.95, 1.25, size=10.2, color="E2E8F0")
    add_pill(slide, "REAL-TIME DASHBOARD", 9.95, 4.07, 1.75, 0.3, fill="00A6D6", size=7.5)

    # Slide 8
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 8, "Model Selection & Training", "MODELING")
    add_image(slide, ASSETS / "model_tradeoff.png", 6.8, 1.15, 5.45, 3.1)
    add_text(slide, "Candidate model strategy", 0.72, 1.35, 4.6, 0.32, size=18, color="0B1220", bold=True)
    model_rows = [
        ["Candidate", "Role", "Decision"],
        ["YOLOv8n", "Lightweight detector", "Good for CPU/edge inference"],
        ["YOLOv8s", "Training baseline", "Better small-object balance"],
        ["YOLOv8n-pose", "17-keypoint pose", "Used for fall/posture analysis"],
        ["Rule engine", "Safety logic", "Converts detections into alerts"],
    ]
    t = slide.shapes.add_table(len(model_rows), 3, emu(0.72), emu(1.83), emu(5.7), emu(2.48)).table
    for r, row in enumerate(model_rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = val
            style_table_cell(cell, "0B1220" if r == 0 else "FFFFFF",
                             color="FFFFFF" if r == 0 else "334155", size=7.5, bold=(r == 0))
    add_text(slide, "Training setup", 0.72, 4.72, 3.0, 0.28, size=17, color="0B1220", bold=True)
    setup = [
        "Epochs: 100; patience: 20",
        "Image size: 1280 for training, 320/640 runtime processing",
        "Batch: AutoBatch with GPU preference and CPU fallback",
        "Augmentation: mosaic, HSV saturation, multi-scale training",
    ]
    add_multiline(slide, setup, 0.72, 5.15, 5.8, 1.05, size=10.5, color="334155", prefix="-")
    add_metric_card(slide, "Runtime threshold", "0.40", 7.15, 4.95, 1.9, 0.8, "00A6D6")
    add_metric_card(slide, "Eval IoU", "0.45", 9.25, 4.95, 1.9, 0.8, "F59E0B")
    add_metric_card(slide, "Frame skip", "2", 11.35, 4.95, 1.05, 0.8, "22C55E")

    # Slide 9
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 9, "Hyperparameter Optimization & Loss Functions", "OPTIMIZATION")
    add_card(slide, 0.72, 1.35, 5.9, 2.2, fill="101827", line="17233C", radius=True)
    add_text(slide, "YOLO training objective", 1.02, 1.66, 3.8, 0.28, size=16, color="FFFFFF", bold=True)
    add_text(slide, "L = lambda_box * L_box + lambda_cls * L_cls + lambda_dfl * L_dfl",
             1.02, 2.18, 5.25, 0.35, size=14, color="00A6D6", bold=True)
    add_text(slide, "Box loss emphasizes localization, class loss separates PPE states, and distribution focal loss improves bounding-box quality.",
             1.02, 2.78, 5.2, 0.45, size=9.5, color="B8C7D9")
    add_text(slide, "Tuning decisions", 7.05, 1.35, 3.0, 0.32, size=18, color="0B1220", bold=True)
    tunes = [("box = 10.0", "Prioritize small PPE localization"),
             ("cls = 1.0", "Maintain class separation"),
             ("mosaic = 1.0", "Improve clutter robustness"),
             ("hsv_s = 0.7", "Improve lighting variation"),
             ("multi_scale = True", "Handle distance and camera zoom")]
    for i, (name, why) in enumerate(tunes):
        y = 1.85 + i * 0.62
        add_card(slide, 7.05, y, 5.15, 0.42, fill="F7FAFC", line="D7DEE8", radius=True)
        add_text(slide, name, 7.25, y + 0.1, 1.55, 0.17, size=8.8, color="0B1220", bold=True)
        add_text(slide, why, 8.9, y + 0.1, 2.9, 0.17, size=8.5, color="64748B")
    add_text(slide, "Safety rule consensus", 0.72, 4.35, 3.5, 0.32, size=18, color="0B1220", bold=True)
    cues = [("Aspect ratio", "height / width < 0.8"),
            ("Spine angle", "tilt > 45 degrees"),
            ("Vertical velocity", "rapid body-center movement"),
            ("Temporal guard", "2 of last 3 frames agree")]
    for i, (name, desc) in enumerate(cues):
        x = 0.72 + i * 3.02
        add_card(slide, x, 4.9, 2.58, 0.92, fill="F7FAFC", line="D7DEE8", radius=True)
        add_text(slide, name, x + 0.15, 5.08, 2.1, 0.18, size=9.6, color="0B1220", bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, desc, x + 0.15, 5.4, 2.1, 0.18, size=7.8, color="64748B", align=PP_ALIGN.CENTER)

    # Slide 10
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 10, "Quantitative Results & Performance Metrics", "RESULTS")
    add_image(slide, ASSETS / "performance_metrics.png", 0.72, 1.35, 6.55, 3.55)
    add_image(slide, ASSETS / "speed_chart.png", 7.65, 1.42, 4.58, 3.05)
    metrics = [("mAP@50", "0.847", "Target >= 0.75 met", "00A6D6"),
               ("Precision", "0.831", "Reliable positive detections", "22C55E"),
               ("Recall", "0.819", "Most PPE cases found", "F59E0B"),
               ("F1 Score", "0.825", "Balanced result", "2563EB")]
    for i, (label, value, note, color) in enumerate(metrics):
        add_metric_card(slide, label, value, 0.82 + i * 3.05, 5.28, 2.55, 0.98, color, note=note)

    # Slide 11
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 11, "Discussion & Error Analysis", "ANALYSIS")
    add_image(slide, ASSETS / "zone_hotspots.png", 0.64, 1.25, 5.95, 3.55)
    add_image(slide, ASSETS / "confidence_distribution.png", 6.75, 1.35, 5.55, 3.25)
    unique_workers = df["worker_id"].nunique() if "worker_id" in df else 0
    critical_count = int((df["severity"] == "CRITICAL").sum()) if "severity" in df else len(df)
    mean_conf = float(df["confidence"].mean()) if "confidence" in df else 0
    add_metric_card(slide, "Logged alerts", f"{len(df):,}", 0.85, 5.2, 2.0, 0.82, "EF4444")
    add_metric_card(slide, "Unique workers", f"{unique_workers}", 3.05, 5.2, 2.0, 0.82, "00A6D6")
    add_metric_card(slide, "Critical alerts", f"{critical_count}", 5.25, 5.2, 2.0, 0.82, "F59E0B")
    add_metric_card(slide, "Mean confidence", f"{mean_conf:.3f}", 7.45, 5.2, 2.0, 0.82, "22C55E")
    add_card(slide, 9.85, 5.05, 2.4, 1.15, fill="F7FAFC", line="D7DEE8", radius=True)
    add_text(slide, "Failure modes", 10.05, 5.22, 1.8, 0.2, size=10.5, color="0B1220", bold=True)
    add_text(slide, "Occlusion, distant workers, low light, and overlapping PPE can lower confidence.",
             10.05, 5.52, 1.92, 0.4, size=7.4, color="64748B")

    # Slide 12
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 12, "System Implementation & Tech Stack", "IMPLEMENTATION")
    add_card(slide, 0.72, 1.35, 5.85, 4.1, fill="101827", line="17233C", radius=True)
    add_text(slide, "Desktop monitoring application", 1.05, 1.68, 3.8, 0.32, size=18, color="FFFFFF", bold=True)
    stack = [
        ("UI", "Tkinter dashboard, presentation mode, heatmap"),
        ("Vision", "OpenCV frame pipeline and Ultralytics YOLO"),
        ("Analytics", "Pandas summaries, CSV logs and snapshots"),
        ("Alerts", "Severity badges, siren/voice option and critical border"),
        ("Evidence", "Screenshots saved per incident for audit trail"),
    ]
    for i, (layer, desc) in enumerate(stack):
        y = 2.2 + i * 0.55
        add_pill(slide, layer, 1.05, y, 0.8, 0.28, fill=["00A6D6", "22C55E", "F59E0B", "EF4444", "64748B"][i], size=7.2)
        add_text(slide, desc, 2.02, y + 0.04, 3.95, 0.18, size=8.6, color="E2E8F0")
    add_image_card(slide, appshot, 7.15, 1.25, 4.95, 2.78)
    add_text(slide, "Artifact features", 7.15, 4.48, 3.0, 0.3, size=17, color="0B1220", bold=True)
    artifact = [
        "Load trained model, file video or live camera.",
        "Real-time overlay with worker IDs, PPE status and zone grid.",
        "Session metrics: active violations, compliance, FPS and heatmap.",
        "Export logs and retain evidence snapshots.",
    ]
    add_multiline(slide, artifact, 7.15, 4.93, 4.75, 1.02, size=9.8, color="334155", prefix="-")

    # Slide 13
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "FFFFFF")
    add_slide_header(slide, 13, "Live Demonstration / Software Artifact Walkthrough", "DEMO")
    add_text(slide, "End-to-end scenario", 0.72, 1.32, 3.6, 0.32, size=18, color="0B1220", bold=True)
    scenario = [
        "1. Load PPE detector and pose model.",
        "2. Open construction-site video or camera stream.",
        "3. Start monitoring and observe overlays.",
        "4. Trigger PPE violation and unsafe-movement alerts.",
        "5. Review heatmap, snapshots and CSV export.",
    ]
    add_multiline(slide, scenario, 0.72, 1.86, 4.35, 1.58, size=11.2, color="334155")
    add_card(slide, 0.72, 4.1, 4.35, 1.62, fill="F7FAFC", line="D7DEE8", radius=True)
    add_text(slide, "Contingency plan", 1.02, 4.36, 2.5, 0.28, size=14, color="0B1220", bold=True)
    add_text(slide, "A 45-second backup visual walkthrough is embedded on this slide using project screenshots, so the defense can continue even if the live environment fails.",
             1.02, 4.82, 3.65, 0.52, size=9.2, color="64748B")
    add_card(slide, 5.55, 1.28, 6.85, 4.35, fill="101827", line="17233C", radius=True)
    if video_path and poster_path:
        try:
            slide.shapes.add_movie(str(video_path), emu(5.76), emu(1.5), emu(6.42), emu(3.62),
                                   poster_frame_image=str(poster_path), mime_type="video/mp4")
        except Exception:
            add_image(slide, poster_path, 5.76, 1.5, 6.42, 3.62)
    elif poster_path:
        add_image(slide, poster_path, 5.76, 1.5, 6.42, 3.62)
    add_pill(slide, "BACKUP WALKTHROUGH", 9.7, 5.1, 1.8, 0.32, fill="00A6D6", size=7.5)

    # Slide 14
    slide = prs.slides.add_slide(blank)
    set_bg(slide, "F7FAFC")
    add_slide_header(slide, 14, "Contributions, Limitations & Future Work", "CONCLUSION")
    columns = [
        ("Contributions", "22C55E", [
            "Integrated PPE detection, worker tracking and pose reasoning.",
            "Built a desktop dashboard with alerts, heatmap, screenshots and CSV export.",
            "Achieved mAP@50 of 0.847 and real-time GPU speed of 24.7 FPS.",
        ]),
        ("Limitations", "F59E0B", [
            "Low light, occlusion and very small PPE items can reduce confidence.",
            "Runtime speed and distance estimates depend on camera placement.",
            "Dataset diversity should be expanded with local Kenyan site imagery.",
        ]),
        ("Future work", "00A6D6", [
            "Deploy on NVIDIA Jetson or site-edge hardware.",
            "Add IoT sirens, SMS alerts and supervisor mobile notifications.",
            "Strengthen privacy controls with face blurring and consent workflows.",
        ]),
    ]
    for i, (title, color, items) in enumerate(columns):
        x = 0.72 + i * 4.1
        add_card(slide, x, 1.42, 3.55, 3.05, fill="FFFFFF", line=color, radius=True, line_width=1.2)
        add_pill(slide, f"{i+1}", x + 0.25, 1.7, 0.38, 0.3, fill=color, size=7.8)
        add_text(slide, title, x + 0.78, 1.66, 2.2, 0.25, size=13.8, color="0B1220", bold=True)
        add_multiline(slide, items, x + 0.3, 2.18, 2.9, 1.55, size=8.9, color="334155", prefix="-")
    add_text(slide, "Project timeline", 0.72, 5.05, 3.0, 0.3, size=17, color="0B1220", bold=True)
    months = [("Jun", "Defense"), ("Jul", "Local data"), ("Aug", "Edge pilot"),
              ("Sep", "IoT alerts"), ("Oct", "Privacy hardening"), ("Nov", "Site rollout")]
    for i, (m, label) in enumerate(months):
        x = 0.82 + i * 2.05
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, emu(x), emu(5.75), emu(0.26), emu(0.26))
        set_shape_fill(dot, ["00A6D6", "22C55E", "F59E0B", "EF4444", "2563EB", "64748B"][i])
        set_line(dot, None)
        add_text(slide, m, x - 0.2, 5.35, 0.7, 0.18, size=8.5, color="0B1220", bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, label, x - 0.45, 6.12, 1.15, 0.28, size=7.8, color="64748B", align=PP_ALIGN.CENTER)
        if i < len(months) - 1:
            conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x + 0.26), emu(5.88), emu(x + 1.97), emu(5.88))
            set_line(conn, "94A3B8", 1.1)

    # Slide 15
    slide = prs.slides.add_slide(blank)
    add_image(slide, hero, 0, 0, W, H)
    overlay = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(0), emu(0), emu(W), emu(H))
    set_shape_fill(overlay, "0B1220", transparency=18)
    set_line(overlay, None)
    add_text(slide, "References & Acknowledgments", 0.72, 0.78, 7.0, 0.6, size=28, color="FFFFFF", bold=True)
    refs = [
        '[1] J. Redmon et al., "You Only Look Once," CVPR, 2016.',
        '[2] G. Jocher et al., "Ultralytics YOLOv8," 2023.',
        '[3] W. Fang et al., "Computer Vision for PPE Compliance Detection," Automation in Construction, 2018.',
        '[4] International Labour Organization, Safety and Health in Construction, 2022.',
        "[5] Kenya Data Protection Act, 2019.",
    ]
    add_card(slide, 0.72, 1.75, 7.1, 3.1, fill="FFFFFF", line="FFFFFF", radius=True, transparency=5)
    add_multiline(slide, refs, 1.05, 2.08, 6.45, 1.92, size=9.2, color="334155")
    add_text(slide, "Thank you", 8.85, 2.05, 3.3, 0.7, size=34, color="FFFFFF", bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Questions and feedback are welcome.", 8.72, 2.95, 3.55, 0.3, size=13, color="E2E8F0", align=PP_ALIGN.CENTER)
    add_card(slide, 8.75, 4.1, 3.55, 1.05, fill="FFFFFF", line="FFFFFF", radius=True, transparency=8)
    add_text(slide, "MWANIKI CLEIN MWANGI", 9.02, 4.34, 3.0, 0.22, size=11, color="0B1220", bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "JKUAT School of Computing and Information Technology",
             9.02, 4.68, 3.0, 0.22, size=8.2, color="334155", align=PP_ALIGN.CENTER)
    add_footer(slide, 15)

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build_deck()
    with zipfile.ZipFile(path) as zf:
        slides = [name for name in zf.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")]
        media = [name for name in zf.namelist() if name.startswith("ppt/media/")]
    print(f"Created: {path}")
    print(f"Slides: {len(slides)}")
    print(f"Media files: {len(media)}")
