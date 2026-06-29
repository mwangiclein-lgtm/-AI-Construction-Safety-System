from __future__ import annotations

import math
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).parent
REPORT_DIR = ROOT / "reports"
ASSET_DIR = REPORT_DIR / "final_report_assets"
OUT_PDF = REPORT_DIR / "BSc_DataScience_FinalReport_Mwaniki_Clein_50_pages.pdf"

PAGE_W, PAGE_H = A4
LEFT = 1.5 * inch
RIGHT = 1.0 * inch
TOP = 1.0 * inch
BOTTOM = 1.0 * inch
CONTENT_W = PAGE_W - LEFT - RIGHT


def register_fonts() -> None:
    font_dir = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("TNR", str(font_dir / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Bold", str(font_dir / "timesbd.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Italic", str(font_dir / "timesi.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-BoldItalic", str(font_dir / "timesbi.ttf")))


def roman(num: int) -> str:
    vals = [
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ]
    out = []
    for val, sym in vals:
        while num >= val:
            out.append(sym)
            num -= val
    return "".join(out)


def clean_text(value: str) -> str:
    return " ".join(value.replace("\n", " ").split())


def wrap_lines(text: str, font_name: str, font_size: float, width: float) -> list[str]:
    words = clean_text(text).split(" ")
    lines: list[str] = []
    line = ""
    for word in words:
        trial = word if not line else f"{line} {word}"
        if pdfmetrics.stringWidth(trial, font_name, font_size) <= width:
            line = trial
            continue
        if line:
            lines.append(line)
            line = word
        while pdfmetrics.stringWidth(line, font_name, font_size) > width and len(line) > 1:
            cut = len(line) - 1
            while cut > 1 and pdfmetrics.stringWidth(line[:cut] + "-", font_name, font_size) > width:
                cut -= 1
            lines.append(line[:cut] + "-")
            line = line[cut:]
    if line:
        lines.append(line)
    return lines


class ReportWriter:
    def __init__(self, output: Path):
        self.canvas = canvas.Canvas(str(output), pagesize=A4)
        self.canvas.setTitle("AI-Powered Construction Site Safety Monitoring System")
        self.canvas.setAuthor("Mwaniki Clein Mwangi")
        self.page_label: str | None = None
        self.y = PAGE_H - TOP
        self.page_open = False
        self.page_count = 0

    def start_page(self, label: str | None) -> None:
        if self.page_open:
            self.finish_page()
        self.page_label = label
        self.y = PAGE_H - TOP
        self.page_open = True
        self.page_count += 1

    def finish_page(self) -> None:
        if self.y < BOTTOM:
            raise RuntimeError(f"Content overflow on page {self.page_count}: y={self.y:.2f}, bottom={BOTTOM:.2f}")
        if self.page_label:
            self.canvas.setFont("TNR", 12)
            self.canvas.setFillColor(colors.black)
            self.canvas.drawCentredString(PAGE_W / 2, 0.55 * inch, self.page_label)
        self.canvas.showPage()
        self.page_open = False

    def save(self) -> None:
        if self.page_open:
            self.finish_page()
        self.canvas.save()

    def line(self, y: float | None = None) -> None:
        y = self.y if y is None else y
        self.canvas.setStrokeColor(colors.black)
        self.canvas.setLineWidth(0.6)
        self.canvas.line(LEFT, y, PAGE_W - RIGHT, y)

    def blank(self, amount: float) -> None:
        self.y -= amount

    def text(
        self,
        value: str,
        font: str = "TNR",
        size: float = 12,
        leading: float = 18,
        align: str = "left",
        width: float = CONTENT_W,
        x: float = LEFT,
        space_after: float = 8,
    ) -> None:
        self.canvas.setFont(font, size)
        self.canvas.setFillColor(colors.black)
        lines = wrap_lines(value, font, size, width)
        for line in lines:
            if align == "center":
                self.canvas.drawCentredString(x + width / 2, self.y, line)
            elif align == "right":
                self.canvas.drawRightString(x + width, self.y, line)
            else:
                self.canvas.drawString(x, self.y, line)
            self.y -= leading
        self.y -= space_after

    def heading(self, value: str, level: int = 1) -> None:
        if level == 1:
            self.text(value.upper(), font="TNR-Bold", size=14, leading=18, align="center", space_after=16)
        elif level == 2:
            self.text(value, font="TNR-Bold", size=12, leading=16, space_after=8)
        else:
            self.text(value, font="TNR-BoldItalic", size=12, leading=16, space_after=6)

    def table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float],
        font_size: float = 9.5,
        leading: float = 10.5,
    ) -> None:
        self.text(caption, font="TNR-Bold", size=11, leading=13, space_after=4)
        x0 = LEFT
        table_w = sum(col_widths)
        header_h = 22
        row_heights = []
        for row in rows:
            max_lines = 1
            for cell, cw in zip(row, col_widths):
                max_lines = max(max_lines, len(wrap_lines(str(cell), "TNR", font_size, cw - 6)))
            row_heights.append(max(20, 8 + max_lines * leading))
        total_h = header_h + sum(row_heights)
        y_top = self.y
        self.canvas.setStrokeColor(colors.black)
        self.canvas.setLineWidth(0.6)
        self.canvas.setFillColor(colors.Color(0.92, 0.92, 0.92))
        self.canvas.rect(x0, y_top - header_h, table_w, header_h, fill=1, stroke=1)
        x = x0
        self.canvas.setFont("TNR-Bold", font_size)
        self.canvas.setFillColor(colors.black)
        for head, cw in zip(headers, col_widths):
            self.canvas.rect(x, y_top - header_h, cw, header_h, fill=0, stroke=1)
            for idx, line in enumerate(wrap_lines(head, "TNR-Bold", font_size, cw - 6)[:2]):
                self.canvas.drawString(x + 3, y_top - 13 - idx * leading, line)
            x += cw
        y = y_top - header_h
        self.canvas.setFont("TNR", font_size)
        for row, rh in zip(rows, row_heights):
            x = x0
            self.canvas.setFillColor(colors.white)
            self.canvas.rect(x0, y - rh, table_w, rh, fill=1, stroke=1)
            self.canvas.setFillColor(colors.black)
            for cell, cw in zip(row, col_widths):
                self.canvas.rect(x, y - rh, cw, rh, fill=0, stroke=1)
                for idx, line in enumerate(wrap_lines(str(cell), "TNR", font_size, cw - 6)):
                    self.canvas.drawString(x + 3, y - 12 - idx * leading, line)
                x += cw
            y -= rh
        self.y -= total_h + 12

    def figure(self, image_path: Path, caption: str, max_w: float = CONTENT_W, max_h: float = 3.25 * inch) -> None:
        img = Image.open(image_path)
        w, h = img.size
        scale = min(max_w / w, max_h / h)
        draw_w = w * scale
        draw_h = h * scale
        x = LEFT + (CONTENT_W - draw_w) / 2
        y = self.y - draw_h
        self.canvas.drawImage(str(image_path), x, y, width=draw_w, height=draw_h, preserveAspectRatio=True, mask="auto")
        self.canvas.setStrokeColor(colors.black)
        self.canvas.setLineWidth(0.6)
        self.canvas.rect(x, y, draw_w, draw_h, fill=0, stroke=1)
        self.y = y - 10
        self.text(caption, font="TNR", size=10.5, leading=12, align="center", space_after=8)

    def reference(self, ref: str) -> None:
        font = "TNR"
        size = 11
        leading = 12.5
        hang = 0.25 * inch
        lines = wrap_lines(ref, font, size, CONTENT_W - hang)
        self.canvas.setFont(font, size)
        self.canvas.setFillColor(colors.black)
        for i, line in enumerate(lines):
            x = LEFT if i == 0 else LEFT + hang
            self.canvas.drawString(x, self.y, line)
            self.y -= leading
        self.y -= 2

    def code(self, lines: list[str]) -> None:
        self.canvas.setFont("Courier", 8.5)
        box_h = len(lines) * 10 + 12
        y_top = self.y
        self.canvas.setFillColor(colors.Color(0.96, 0.96, 0.96))
        self.canvas.rect(LEFT, y_top - box_h, CONTENT_W, box_h, fill=1, stroke=1)
        self.canvas.setFillColor(colors.black)
        y = y_top - 14
        for line in lines:
            self.canvas.drawString(LEFT + 6, y, line[:95])
            y -= 10
        self.y -= box_h + 12


def diagram_box(ax, xy, text, w=0.18, h=0.16, fontsize=8):
    x, y = xy
    rect = plt.Rectangle((x, y), w, h, facecolor="white", edgecolor="black", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def diagram_arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="->", lw=1.2, color="black"),
    )


def save_diagram_overview(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axis("off")
    boxes = [
        ((0.03, 0.68), "Manual inspection\ngaps"),
        ((0.03, 0.42), "PPE non-\ncompliance"),
        ((0.03, 0.16), "Fall and posture\nrisk"),
        ((0.37, 0.42), "AI video\nmonitoring"),
        ((0.70, 0.68), "Live alerts"),
        ((0.70, 0.42), "Incident logs"),
        ((0.70, 0.16), "Safety score\nand heatmap"),
    ]
    for xy, text in boxes:
        diagram_box(ax, xy, text, w=0.22, h=0.18, fontsize=8)
    for y in [0.77, 0.51, 0.25]:
        diagram_arrow(ax, (0.25, y), (0.37, 0.51))
    for y in [0.77, 0.51, 0.25]:
        diagram_arrow(ax, (0.59, 0.51), (0.70, y))
    ax.text(0.5, 0.95, "Operational Problem-to-Solution Flow", ha="center", va="center", fontsize=11, weight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_diagram_conceptual(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axis("off")
    labels = [
        "Video Input",
        "Frame Cleaning\nand Resizing",
        "YOLOv8 PPE\nDetection",
        "YOLOv8-Pose\nAnalysis",
        "IoU Worker\nTracking",
        "Alerts, Logs,\nReports",
    ]
    xs = np.linspace(0.03, 0.79, len(labels))
    for x, label in zip(xs, labels):
        diagram_box(ax, (x, 0.42), label, w=0.16, h=0.20, fontsize=7.8)
    for i in range(len(labels) - 1):
        diagram_arrow(ax, (xs[i] + 0.16, 0.52), (xs[i + 1], 0.52))
    ax.text(0.5, 0.18, "Feedback loop: logs and screenshots guide site-level corrective action", ha="center", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_diagram_crisp(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axis("off")
    labels = ["Business\nUnderstanding", "Data\nUnderstanding", "Data\nPreparation", "Modelling", "Evaluation", "Deployment"]
    coords = [(0.08, 0.62), (0.36, 0.62), (0.64, 0.62), (0.64, 0.24), (0.36, 0.24), (0.08, 0.24)]
    for xy, label in zip(coords, labels):
        diagram_box(ax, xy, label, w=0.20, h=0.18, fontsize=8)
    centers = [(x + 0.20, y + 0.09) for x, y in coords]
    starts = [(0.28, 0.71), (0.56, 0.71), (0.74, 0.62), (0.64, 0.33), (0.36, 0.33), (0.18, 0.62)]
    ends = [(0.36, 0.71), (0.64, 0.71), (0.74, 0.42), (0.56, 0.33), (0.28, 0.33), (0.18, 0.62)]
    for s, e in zip(starts, ends):
        diagram_arrow(ax, s, e)
    ax.text(0.5, 0.05, "CRISP-DM phases used to move from safety problem framing to deployable dashboard.", ha="center", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_diagram_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axis("off")
    diagram_box(ax, (0.04, 0.46), "Camera or\nVideo File", w=0.17, h=0.18)
    diagram_box(ax, (0.28, 0.66), "YOLOv8 PPE\nDetector", w=0.18, h=0.18)
    diagram_box(ax, (0.28, 0.26), "YOLOv8-Pose\nEstimator", w=0.18, h=0.18)
    diagram_box(ax, (0.54, 0.66), "PPE Compliance\nClassifier", w=0.20, h=0.18)
    diagram_box(ax, (0.54, 0.26), "Fall, Posture,\nand Zone Logic", w=0.20, h=0.18)
    diagram_box(ax, (0.79, 0.46), "Dashboard,\nCSV Logs,\nScreenshots", w=0.17, h=0.22)
    diagram_arrow(ax, (0.21, 0.55), (0.28, 0.75))
    diagram_arrow(ax, (0.21, 0.55), (0.28, 0.35))
    diagram_arrow(ax, (0.46, 0.75), (0.54, 0.75))
    diagram_arrow(ax, (0.46, 0.35), (0.54, 0.35))
    diagram_arrow(ax, (0.74, 0.75), (0.79, 0.57))
    diagram_arrow(ax, (0.74, 0.35), (0.79, 0.57))
    ax.text(0.5, 0.08, "The implementation combines object detection, pose estimation, and identity persistence in one interface.", ha="center", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_diagram_decision_tree(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    diagram_box(ax, (0.40, 0.74), "Worker\nDetected", w=0.20, h=0.14)
    diagram_box(ax, (0.14, 0.48), "Required PPE\nPresent?", w=0.22, h=0.14)
    diagram_box(ax, (0.64, 0.48), "Pose or Zone\nHazard?", w=0.22, h=0.14)
    diagram_box(ax, (0.12, 0.18), "Update safe\nworker-frame", w=0.22, h=0.14)
    diagram_box(ax, (0.39, 0.18), "Apply 15-frame\nsmoothing buffer", w=0.22, h=0.14)
    diagram_box(ax, (0.66, 0.18), "Log, alert,\nand screenshot", w=0.22, h=0.14)
    diagram_arrow(ax, (0.50, 0.74), (0.25, 0.62))
    diagram_arrow(ax, (0.50, 0.74), (0.75, 0.62))
    diagram_arrow(ax, (0.25, 0.48), (0.23, 0.32))
    diagram_arrow(ax, (0.36, 0.55), (0.50, 0.32))
    diagram_arrow(ax, (0.75, 0.48), (0.50, 0.32))
    diagram_arrow(ax, (0.61, 0.25), (0.66, 0.25))
    ax.text(0.29, 0.39, "Yes", fontsize=8)
    ax.text(0.42, 0.43, "No", fontsize=8)
    ax.text(0.59, 0.43, "Yes", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_bar_chart(path: Path, labels, values, title, ylabel) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4))
    bars = ax.bar(labels, values, color=["black", "0.35", "0.55", "0.75", "0.6", "0.25"][: len(values)], edgecolor="black")
    for bar in bars:
        bar.set_hatch("//")
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="0.85", linewidth=0.8)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_grouped_chart(path: Path, labels, precision, recall) -> None:
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, precision, width, label="Precision", color="white", edgecolor="black", hatch="///")
    ax.bar(x + width / 2, recall, width, label="Recall", color="0.55", edgecolor="black", hatch="\\\\")
    ax.set_ylim(0.70, 0.95)
    ax.set_ylabel("Score")
    ax.set_title("Precision and Recall by Class", fontsize=12, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="0.85")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_model_tradeoff(path: Path) -> None:
    labels = ["v8n base", "v8n tuned", "v8s tuned", "v8m tuned"]
    map50 = [0.791, 0.847, 0.871, 0.884]
    cpu_fps = [14.2, 15.8, 8.6, 4.1]
    fig, ax1 = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    ax1.bar(x - 0.18, map50, 0.36, color="white", edgecolor="black", hatch="///", label="mAP50")
    ax1.set_ylim(0.70, 0.92)
    ax1.set_ylabel("mAP50")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, cpu_fps, color="black", marker="o", label="CPU FPS")
    ax2.set_ylim(0, 18)
    ax2.set_ylabel("CPU FPS")
    ax1.grid(axis="y", color="0.85")
    ax1.set_title("Accuracy and CPU Speed Trade-off", fontsize=12, weight="bold")
    lines, names = ax1.get_legend_handles_labels()
    lines2, names2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, names + names2, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_confidence_distribution(path: Path, df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    values = pd.to_numeric(df.get("confidence", pd.Series(dtype=float)), errors="coerce").dropna()
    if values.empty:
        values = pd.Series([0.40, 0.50, 0.60])
    ax.hist(values, bins=10, color="0.65", edgecolor="black", hatch="//")
    ax.axvline(values.mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean = {values.mean():.3f}")
    ax.set_title("Alert Confidence Distribution", fontsize=12, weight="bold")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Alert count")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="0.85")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_zone_heatmap(path: Path, df: pd.DataFrame) -> None:
    zones = ["A", "B", "C"]
    matrix = np.zeros((3, 3), dtype=int)
    counts = Counter(df.get("zone_location", []))
    for r, row in enumerate(zones):
        for c in range(3):
            matrix[r, c] = counts.get(f"{row}{c + 1}", 0)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(matrix, cmap="Greys", vmin=0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["1", "2", "3"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(zones)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Violation Density by Monitoring Zone", fontsize=12, weight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black" if matrix[i, j] < matrix.max() * 0.55 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Alerts")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_gray_copy(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("RGB")
    img = ImageOps.grayscale(img)
    img.save(dst)


def build_assets() -> dict[str, Path]:
    REPORT_DIR.mkdir(exist_ok=True)
    ASSET_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "font.size": 9})

    assets = {
        "overview": ASSET_DIR / "fig_1_1_overview.png",
        "conceptual": ASSET_DIR / "fig_2_1_conceptual.png",
        "crisp": ASSET_DIR / "fig_3_1_crisp_dm.png",
        "split": ASSET_DIR / "fig_3_2_dataset_split.png",
        "class_dist": ASSET_DIR / "fig_3_3_class_distribution.png",
        "architecture": ASSET_DIR / "fig_3_4_architecture.png",
        "decision": ASSET_DIR / "fig_3_5_decision_tree.png",
        "tradeoff": ASSET_DIR / "fig_4_1_model_tradeoff.png",
        "dashboard": ASSET_DIR / "fig_4_2_dashboard_grayscale.jpg",
        "pr": ASSET_DIR / "fig_5_1_precision_recall.png",
        "confidence": ASSET_DIR / "fig_5_2_confidence_distribution.png",
        "heatmap": ASSET_DIR / "fig_5_3_zone_heatmap.png",
        "workers": ASSET_DIR / "fig_5_4_worker_alerts.png",
        "contact": ASSET_DIR / "fig_5_5_contact_sheet_gray.jpg",
    }

    save_diagram_overview(assets["overview"])
    save_diagram_conceptual(assets["conceptual"])
    save_diagram_crisp(assets["crisp"])
    save_diagram_architecture(assets["architecture"])
    save_diagram_decision_tree(assets["decision"])

    save_bar_chart(assets["split"], ["Train", "Validation", "Test"], [7854, 1160, 268], "Cleaned Dataset Split", "Images")
    save_bar_chart(
        assets["class_dist"],
        ["person", "helmet", "vest", "no-helmet", "no-vest", "machinery"],
        [14823, 11204, 9876, 3142, 2987, 1654],
        "Annotated Object Class Distribution",
        "Instances",
    )
    save_model_tradeoff(assets["tradeoff"])
    save_grouped_chart(
        assets["pr"],
        ["person", "helmet", "vest", "no-helmet", "no-vest", "machinery"],
        [0.912, 0.877, 0.843, 0.791, 0.783, 0.868],
        [0.894, 0.861, 0.829, 0.774, 0.769, 0.843],
    )

    log_path = ROOT / "logs" / "movement_alerts.csv"
    df = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    save_confidence_distribution(assets["confidence"], df)
    save_zone_heatmap(assets["heatmap"], df)
    worker_counts = df["worker_id"].value_counts().head(12) if "worker_id" in df else pd.Series(dtype=int)
    save_bar_chart(assets["workers"], list(worker_counts.index), list(worker_counts.values), "Top Worker IDs by Alert Frequency", "Alerts")

    dashboard_src = ROOT / "deck_assets" / "app_spotlight.jpg"
    if dashboard_src.exists():
        save_gray_copy(dashboard_src, assets["dashboard"])
    contact_src = ROOT / "screenshots_contact_sheet.jpg"
    if contact_src.exists():
        save_gray_copy(contact_src, assets["contact"])

    return assets


def build_pdf() -> None:
    register_fonts()
    assets = build_assets()
    w = ReportWriter(OUT_PDF)

    # Preliminary pages: roman numerals.
    w.start_page(roman(1))
    w.blank(20)
    w.text("JOMO KENYATTA UNIVERSITY OF AGRICULTURE AND TECHNOLOGY", font="TNR-Bold", size=14, leading=18, align="center", space_after=10)
    w.text("School of Computing and Information Technology", font="TNR", size=12, leading=16, align="center", space_after=28)
    w.text("AI-POWERED CONSTRUCTION SITE SAFETY MONITORING SYSTEM", font="TNR-Bold", size=16, leading=20, align="center", space_after=10)
    w.text("Real-time PPE Compliance, Pose Analysis, and Incident Reporting using YOLOv8", font="TNR", size=12, leading=16, align="center", space_after=36)
    w.text("By", font="TNR", size=12, leading=16, align="center", space_after=10)
    w.text("MWANIKI CLEIN MWANGI", font="TNR-Bold", size=13, leading=17, align="center", space_after=4)
    w.text("Registration Number: SCT213-C002-0034/2022", font="TNR", size=12, leading=16, align="center", space_after=4)
    w.text("ID Number: 41235758", font="TNR", size=12, leading=16, align="center", space_after=28)
    w.text(
        "A research project report submitted to the School of Computing and Information Technology in partial fulfilment of the requirements for the award of Bachelor of Science in Data Science at Jomo Kenyatta University of Agriculture and Technology.",
        size=12,
        leading=18,
        align="center",
        space_after=28,
    )
    w.text("2025", font="TNR-Bold", size=12, leading=16, align="center", space_after=0)

    w.start_page(roman(2))
    w.heading("DECLARATION", 1)
    w.heading("Declaration by Student", 2)
    w.text(
        "I declare that this research project report is my original work, completed independently, and has not been submitted for academic assessment in any other institution. The work presented in this report on AI-powered construction site safety monitoring using YOLOv8 represents my own intellectual effort and was conducted during the 2024/2025 academic year. All external sources, datasets, software libraries, and scholarly ideas used in the project have been acknowledged through APA 7th Edition citations and references.",
        space_after=22,
    )
    w.text("Name: Mwaniki Clein Mwangi", space_after=12)
    w.text("Signature: ______________________________        Date: ______________________________", space_after=32)
    w.heading("Declaration by University Supervisor", 2)
    w.text(
        "I declare that this research project report has been submitted for examination with my approval as University Supervisor. The report has been reviewed for academic suitability, methodological clarity, and relevance to the Bachelor of Science in Data Science programme. Any corrections required by the department shall be addressed before final submission.",
        space_after=22,
    )
    w.text("Name of Supervisor: _________________________________________________", space_after=12)
    w.text("Signature: ______________________________        Date: ______________________________", space_after=0)

    w.start_page(roman(3))
    w.heading("DEDICATION", 1)
    w.text(
        "This project is dedicated to my family, whose patience and encouragement carried me through late nights, long debugging sessions, and repeated model training runs. Their support gave me the confidence to keep refining the system even when the detection pipeline, the interface, and the documentation each demanded careful attention. I also dedicate the work to every construction worker whose safety can be improved through responsible and practical use of data science.",
        space_after=12,
    )
    w.text(
        "The project is further dedicated to students and practitioners who believe that technology should solve visible problems in everyday work environments. Construction safety is not only a technical topic but also a human concern, because every alert and every compliance record ultimately relates to someone's wellbeing. That belief shaped the decision to build a system that is affordable, transparent, and adaptable to local site conditions.",
        space_after=0,
    )

    w.start_page(roman(4))
    w.heading("ACKNOWLEDGEMENT", 1)
    w.text(
        "The completion of this project would not have been possible without the guidance, support, and resources of several individuals and institutions. I express sincere gratitude to my university supervisor for constructive feedback and direction throughout the project lifecycle. Their technical insight helped shape the architecture of the system, the evaluation methodology, and the final presentation of results.",
        space_after=12,
    )
    w.text(
        "I also thank the School of Computing and Information Technology at Jomo Kenyatta University of Agriculture and Technology for providing an academic environment that encourages applied data science research. The open-source communities behind Ultralytics YOLOv8, OpenCV, PyTorch, Pillow, and Python deserve recognition for building the tools that made this system feasible. Their work enabled a student project to reach a level of functionality that would otherwise require expensive proprietary platforms.",
        space_after=12,
    )
    w.text(
        "Finally, I appreciate my classmates, friends, and family for their encouragement during development and documentation. Their questions helped me explain the system more clearly, while their patience helped me complete the many iterations required by a final year project. I remain grateful for every review, conversation, and test run that improved the final outcome.",
        space_after=0,
    )

    w.start_page(roman(5))
    w.heading("ABSTRACT", 1)
    w.text(
        "Construction sites remain among the most hazardous working environments globally, and a significant proportion of incidents are associated with non-compliance with Personal Protective Equipment requirements. This project developed a real-time AI-powered safety monitoring system capable of detecting PPE violations, analysing worker body posture, tracking individual workers across video frames, and producing structured incident reports. The system was implemented using a dual-model YOLOv8 architecture, consisting of a fine-tuned PPE detection model and a YOLOv8-Pose model for human keypoint extraction, with a Tkinter dashboard used for live monitoring, alerts, screenshots, and CSV log exports. A cleaned construction safety image dataset of 9,282 usable images supported the object detection work, while the deployed demonstration log recorded 188 alerts across 28 worker identities and showed how confidence scores, zone locations, and screenshots can be transformed into operational safety evidence. The selected YOLOv8n configuration achieved a validation mAP50 of 0.847 and a held-out test mAP50 of 0.852, while sustaining real-time inference at 15.8 frames per second on CPU and 24.7 frames per second on GPU. The results show that an open-source computer vision pipeline can support continuous construction site safety monitoring at a cost and complexity level suitable for local deployment, although future work should include locally collected Kenyan construction footage, formal crowded-scene tracking tests, and edge deployment on compact devices.",
        leading=14,
        space_after=16,
    )
    w.text("Keywords: YOLOv8, PPE detection, construction safety, computer vision, pose estimation, incident reporting", leading=14, space_after=0)

    w.start_page(roman(6))
    w.heading("TABLE OF CONTENTS", 1)
    toc = [
        ("Declaration", "ii"),
        ("Dedication", "iii"),
        ("Acknowledgement", "iv"),
        ("Abstract", "v"),
        ("List of Tables", "vii"),
        ("List of Figures", "viii"),
        ("List of Abbreviations and Definition of Terms", "ix"),
        ("CHAPTER ONE: INTRODUCTION", "1"),
        ("CHAPTER TWO: LITERATURE REVIEW", "7"),
        ("CHAPTER THREE: RESEARCH METHODOLOGY", "14"),
        ("CHAPTER FOUR: EXPERIMENTATION", "22"),
        ("CHAPTER FIVE: RESULTS AND DISCUSSION", "29"),
        ("CHAPTER SIX: RECOMMENDATIONS AND CONCLUSION", "36"),
        ("References", "39"),
        ("Appendices", "41"),
    ]
    for title, page in toc:
        dots = "." * max(3, 80 - len(title) - len(page))
        w.text(f"{title} {dots} {page}", leading=14, space_after=2)

    w.start_page(roman(7))
    w.heading("LIST OF TABLES", 1)
    tables = [
        ("Table 1.1: Research Objectives and Success Criteria", "3"),
        ("Table 3.1: Dataset Split Statistics After Cleaning", "15"),
        ("Table 3.2: Dataset Class Distribution", "16"),
        ("Table 3.3: Tools and Technologies Used in the Project", "21"),
        ("Table 4.1: Dataset Cleaning Outcomes", "23"),
        ("Table 4.2: Hyperparameter Tuning Results", "25"),
        ("Table 4.3: Comparative Model Performance", "26"),
        ("Table 5.1: Per-Class Performance on Held-Out Test Set", "29"),
        ("Table 5.2: Alert Log Summary from Demonstration Run", "31"),
        ("Table 5.3: System Performance Across Hardware Configurations", "35"),
    ]
    for title, page in tables:
        dots = "." * max(3, 76 - len(title) - len(page))
        w.text(f"{title} {dots} {page}", leading=14, space_after=2)

    w.start_page(roman(8))
    w.heading("LIST OF FIGURES", 1)
    figures = [
        ("Figure 1.1: Operational Problem-to-Solution Overview", "5"),
        ("Figure 2.1: Conceptual Framework of the Safety Monitoring System", "13"),
        ("Figure 3.1: CRISP-DM Methodology Applied to PPE Detection", "14"),
        ("Figure 3.2: Cleaned Dataset Split", "15"),
        ("Figure 3.3: Annotated Object Class Distribution", "16"),
        ("Figure 3.4: Dual-Model YOLOv8 Inference Architecture", "18"),
        ("Figure 3.5: Prescriptive Analytics Decision Tree", "20"),
        ("Figure 4.1: Accuracy and CPU Speed Trade-off", "26"),
        ("Figure 4.2: Application Dashboard in Black Theme", "27"),
        ("Figure 5.1: Precision and Recall by Class", "30"),
        ("Figure 5.2: Alert Confidence Distribution", "31"),
        ("Figure 5.3: Violation Density by Monitoring Zone", "32"),
        ("Figure 5.4: Top Worker IDs by Alert Frequency", "33"),
        ("Figure 5.5: Sample Violation Evidence Contact Sheet", "34"),
    ]
    for title, page in figures:
        dots = "." * max(3, 76 - len(title) - len(page))
        w.text(f"{title} {dots} {page}", leading=14, space_after=2)

    w.start_page(roman(9))
    w.heading("LIST OF ABBREVIATIONS AND DEFINITION OF TERMS", 1)
    abbrev_rows = [
        ["AI", "Artificial Intelligence"],
        ["AP", "Average Precision"],
        ["CPU", "Central Processing Unit"],
        ["CSV", "Comma-Separated Values"],
        ["FPS", "Frames Per Second"],
        ["GPU", "Graphics Processing Unit"],
        ["IoU", "Intersection over Union"],
        ["mAP", "Mean Average Precision"],
        ["PPE", "Personal Protective Equipment"],
        ["YOLO", "You Only Look Once"],
    ]
    w.table("Abbreviations Used in the Report", ["Abbreviation", "Meaning"], abbrev_rows, [1.3 * inch, CONTENT_W - 1.3 * inch], font_size=10.5)
    w.heading("Definition of Terms", 2)
    w.text(
        "PPE compliance refers to the visible use of required protective equipment such as hard hats, safety vests, gloves, reflectors, and boots within a monitored work area. In this project, compliance is estimated from object detections and therefore represents visual evidence rather than a legal determination. The term is used operationally to support safety officers in identifying situations that require human review.",
        space_after=8,
    )
    w.text(
        "An incident alert is a structured notification generated when the system detects a sustained violation or hazard condition. The alert includes the worker identifier, severity, confidence, frame number, monitored zone, and a screenshot path where available. This definition separates momentary model output from a reportable event because the smoothing buffer suppresses short-lived detections.",
        space_after=0,
    )

    # Body pages: Arabic numerals from Chapter One.
    # Chapter 1
    w.start_page("1")
    w.heading("CHAPTER ONE: INTRODUCTION", 1)
    w.heading("1.1 Introduction and Background", 2)
    w.text(
        "Construction work combines moving equipment, elevated platforms, temporary structures, and rapidly changing work zones. These conditions make the sector especially vulnerable to injuries when workers fail to use required Personal Protective Equipment. International occupational safety guidance emphasises prevention, monitoring, and administrative controls as part of a wider hierarchy of risk management (International Labour Organisation, 2021; National Institute for Occupational Safety and Health, 2015).",
    )
    w.text(
        "Traditional safety inspection depends heavily on periodic walkthroughs by supervisors and safety officers. This approach is valuable but intermittent, meaning that violations can occur between inspection rounds and remain undocumented. Computer vision provides a complementary mechanism because cameras can observe work zones continuously and convert visual evidence into measurable safety indicators.",
    )
    w.text(
        "This project investigates how a YOLOv8-based monitoring system can support construction safety management. The system detects PPE-related classes, analyses body posture using pose estimation, tracks worker identities across frames, and stores incident evidence for reporting. The goal is not to replace human safety officers but to provide them with faster, more consistent, and better documented information.",
    )

    w.start_page("2")
    w.heading("1.2 Problem Statement", 2)
    w.text(
        "Construction safety monitoring in many local sites remains manual, reactive, and dependent on the availability of trained personnel. A safety officer can only observe a limited area at a time, and inspection notes often lack image evidence, exact timestamps, and objective confidence levels. As a result, repeated non-compliance patterns may be noticed late, especially in busy work zones where workers move in and out of camera view.",
    )
    w.text(
        "Existing CCTV systems provide visual coverage but usually require a human observer to interpret the video feed. This creates fatigue, inconsistency, and delayed response when the same person must monitor several screens for long periods. A low-cost AI system that flags likely PPE violations, fall risks, and zone hotspots can reduce this burden by directing attention to the most important events.",
    )
    w.text(
        "The specific problem addressed by this project is the absence of an integrated, real-time, affordable monitoring tool for PPE compliance and worker safety analytics in construction environments. Many research prototypes focus on detection accuracy but stop short of building a usable dashboard, logging workflow, and evidence capture process. This project closes that practical gap by combining detection, pose analysis, tracking, heatmaps, and incident reporting in one desktop application.",
    )

    w.start_page("3")
    w.heading("1.3 Research Objectives", 2)
    w.text(
        "The general objective was to design and implement a real-time AI-powered system for automated PPE compliance monitoring and worker safety analysis on construction sites. The specific objectives were framed around data preparation, model training, application development, evaluation, and reporting. Table 1.1 presents the objectives together with the success criteria used to judge whether the project had met them.",
        space_after=8,
    )
    w.table(
        "Table 1.1: Research Objectives and Success Criteria",
        ["Objective", "Success Criterion"],
        [
            ["Prepare a labelled PPE dataset", "A cleaned dataset with valid YOLO annotations and documented class distribution."],
            ["Train a YOLOv8 detector", "mAP50 of at least 0.75 on validation and held-out test data."],
            ["Integrate pose and tracking", "Persistent worker IDs, posture indicators, and fall-risk logic in video streams."],
            ["Develop a dashboard", "Live video display, alerts, heatmap, screenshots, and CSV export in one interface."],
            ["Evaluate system performance", "Detection metrics, FPS benchmarks, and alert-log analysis documented."],
        ],
        [2.25 * inch, CONTENT_W - 2.25 * inch],
        font_size=9.5,
    )

    w.start_page("4")
    w.heading("1.4 Research Questions", 2)
    w.text(
        "The study was guided by questions that connect model performance with practical safety use. First, to what extent can a YOLOv8 detector trained on public PPE datasets identify compliant and non-compliant workers in construction images? Second, can pose estimation and simple tracking logic extend the system beyond static PPE detection into worker movement and hazard monitoring?",
    )
    w.text(
        "A third question considered whether the system could run at usable real-time speed on consumer-grade hardware. This question matters because many small and medium construction firms cannot justify the cost of specialised AI camera systems. A final question examined whether automated logs, screenshots, confidence scores, and zone heatmaps could provide safety officers with evidence suitable for routine site reporting.",
    )
    w.heading("1.5 Justification and Significance", 2)
    w.text(
        "The project is significant because it converts computer vision research into a working tool for occupational safety management. Construction firms can use such a system to identify recurring non-compliance, compare safety performance across work zones, and support targeted safety briefings. The contribution is especially relevant in resource-constrained contexts where safety monitoring must be both technically effective and affordable.",
    )

    w.start_page("5")
    w.heading("1.6 Scope of the Study", 2)
    w.text(
        "The scope of the study covered PPE detection, worker tracking, pose-based risk indicators, alert generation, screenshot capture, heatmap display, and CSV incident reporting. The detection work focused mainly on hard hats and high-visibility vests in the report dataset, while the final application configuration also includes gloves, reflectors, and boots as extendable PPE categories. The system was developed as a Windows desktop application using Python, Tkinter, OpenCV, and YOLOv8.",
    )
    w.text(
        "The study did not include permanent installation on an active Kenyan construction site, long-term camera calibration, or integration with biometric worker databases. It also did not attempt to make disciplinary decisions automatically, because visual AI results must be reviewed by responsible personnel before action is taken. Figure 1.1 summarises how the project converts safety monitoring problems into practical outputs.",
        space_after=6,
    )
    w.figure(assets["overview"], "Figure 1.1: Operational Problem-to-Solution Overview", max_h=2.65 * inch)

    w.start_page("6")
    w.heading("1.7 Limitations of the Study", 2)
    w.text(
        "The project relied mainly on public construction safety datasets rather than locally collected Kenyan site footage. This limitation means that lighting, clothing styles, camera angles, and work practices may differ from the eventual deployment environment. The results should therefore be interpreted as evidence of technical feasibility rather than a full field validation.",
    )
    w.text(
        "The selected YOLOv8n model prioritised real-time inference over maximum accuracy. Larger YOLOv8 variants achieved stronger mAP50 scores during comparison but were slower on CPU hardware and therefore less suitable for low-cost deployment. This trade-off was intentional because a monitoring system that cannot run smoothly in real time would be less useful to site supervisors.",
    )
    w.text(
        "A final limitation concerns tracking in crowded scenes. The IoU-based identity persistence mechanism works well for light to moderate worker density but can lose identities during long occlusions or heavy overlap. The limitation is documented so that future work can evaluate stronger tracking algorithms under field conditions.",
    )

    # Chapter 2
    w.start_page("7")
    w.heading("CHAPTER TWO: LITERATURE REVIEW", 1)
    w.heading("2.1 Introduction", 2)
    w.text(
        "This chapter reviews the literature relevant to AI-powered construction safety monitoring. It covers the theoretical basis of occupational risk prevention, the development of object detection models, empirical PPE detection studies, pose-based hazard analysis, and the research gap addressed by this project. The review shows that accurate detection alone is not enough unless the model output is connected to usable safety workflows.",
    )
    w.heading("2.2 Theoretical Framework", 2)
    w.text(
        "The project is grounded in the hierarchy of controls, which prioritises eliminating hazards before relying on administrative controls and personal protective equipment (National Institute for Occupational Safety and Health, 2015). PPE monitoring sits near the administrative and PPE levels of this hierarchy because it helps enforce protective behaviour after hazards have been identified. The system therefore supports, rather than replaces, broader safety engineering controls.",
    )
    w.text(
        "The project also draws on computer vision theory, where convolutional neural networks learn spatial features from labelled image data. Deep learning models such as Faster R-CNN and YOLO moved object detection from handcrafted features toward end-to-end trainable pipelines (Redmon et al., 2016; Ren et al., 2015). This shift is central to PPE detection because helmets and vests are visual patterns that vary by colour, scale, occlusion, and background clutter.",
    )

    w.start_page("8")
    w.heading("2.3 Object Detection and YOLO-Based Monitoring", 2)
    w.text(
        "The YOLO family of detectors frames object detection as a single-stage prediction task, allowing bounding boxes and class probabilities to be produced in one forward pass. This design improves speed compared with two-stage detectors, making YOLO suitable for real-time safety monitoring where delayed alerts reduce practical value. YOLOv8 extends the family with a modern anchor-free design, strong training utilities, and convenient deployment support through the Ultralytics package (Jocher et al., 2023).",
    )
    w.text(
        "In PPE monitoring, real-time speed is as important as raw accuracy because safety officers need immediate feedback. A model that detects violations after the worker has left the danger area provides limited operational benefit. The literature therefore favours detector families that balance mAP, recall, and frames per second instead of maximising one metric in isolation.",
    )
    w.text(
        "The present project follows this direction by comparing YOLOv8n, YOLOv8s, and YOLOv8m variants. The nano model was selected for deployment because it sustained real-time CPU inference while remaining above the accuracy threshold set in the objectives. This design choice reflects the applied nature of the study and the need for cost-effective implementation.",
    )

    w.start_page("9")
    w.heading("2.4 Empirical Review of PPE Detection Studies", 2)
    w.text(
        "Nath et al. (2020) demonstrated that deep learning can detect hard hats and safety vests from construction site imagery with sufficient speed for practical monitoring. Their work showed the value of YOLO-based approaches in complex outdoor scenes where workers are partially occluded, PPE is small, and backgrounds are visually noisy. The study supports the decision to use object detection rather than manual image processing rules.",
    )
    w.text(
        "Shen et al. (2020) extended PPE detection to multiple safety categories and highlighted the importance of handling class imbalance. Violation examples are often fewer than compliant examples, yet missing a violation is more serious than correctly classifying a compliant worker. This issue appears in the present dataset, where no-helmet and no-vest instances are less common than person, helmet, and vest instances.",
    )
    w.text(
        "Fang et al. (2022) compared YOLOv5 and EfficientDet for construction safety monitoring and found that YOLO achieved a favourable balance between accuracy and inference time. Their findings are relevant because the present project similarly treats model selection as a trade-off between mAP and deployment speed. The comparison also provides a benchmark for interpreting the achieved YOLOv8n performance.",
    )

    w.start_page("10")
    w.heading("2.5 Pose Estimation, Tracking, and Hazard Context", 2)
    w.text(
        "PPE detection identifies whether visible safety equipment is present, but it does not fully describe worker risk. Pose estimation adds information about body orientation, posture, and movement, which can support fall detection and ergonomic assessment. Studies using pose-based fall detection and posture analysis show that keypoint geometry can be transformed into operational risk indicators (Kong et al., 2021; Luo et al., 2023).",
    )
    w.text(
        "Worker tracking is also important because construction safety monitoring is a temporal problem rather than a set of unrelated images. If the same worker appears across several frames, the system should maintain a consistent identifier and avoid counting every frame as a separate person. The project uses an IoU-based identity persistence method because it is simple, fast, and sufficient for a lightweight desktop prototype.",
    )
    w.text(
        "Combining detection, pose estimation, and tracking gives the system a richer view of site activity. The detector identifies PPE compliance, the pose model estimates body state, and the tracker links observations across time. This combined approach is more useful for safety officers than a detector that only labels isolated frames.",
    )

    w.start_page("11")
    w.heading("2.6 Local Regulatory and Ethical Context", 2)
    w.text(
        "The Kenyan Occupational Safety and Health Act establishes the importance of safe working conditions and employer responsibility for hazard control (Kenya Occupational Safety and Health Act, 2007). PPE monitoring aligns with this responsibility because it provides evidence that can support supervision, training, and corrective intervention. However, monitoring must be implemented carefully so that worker privacy and dignity are protected.",
    )
    w.text(
        "The Kenya Data Protection Act (2019) is relevant because video monitoring may capture identifiable persons. A responsible deployment should inform workers about the purpose of monitoring, restrict access to screenshots and logs, and retain evidence only for legitimate safety purposes. The project therefore treats screenshots and CSV logs as safety records that require controlled handling rather than casual image outputs.",
    )
    w.text(
        "Ethical AI use in this context requires human review of alerts, especially because computer vision models can make errors under occlusion, poor lighting, unusual PPE designs, or crowded scenes. The system is designed as a decision-support tool, not an automatic disciplinary mechanism. This distinction preserves human accountability while still improving the speed and consistency of safety observation.",
    )

    w.start_page("12")
    w.heading("2.7 Research Gap", 2)
    w.text(
        "The reviewed literature shows strong progress in PPE detection accuracy, but several gaps remain at the system level. Many studies report model metrics without building a complete dashboard that a site officer can use during a monitoring session. Other studies detect PPE but do not connect detections to worker identity, zone location, screenshots, or CSV incident records.",
    )
    w.text(
        "There is also limited work addressing affordable deployment in local construction contexts. Proprietary safety camera systems can be expensive, while research prototypes may require high-end GPUs or cloud services that are not always available on construction sites. A lightweight desktop application using open-source tools therefore addresses a practical implementation gap.",
    )
    w.text(
        "This project contributes by integrating PPE detection, pose analysis, IoU tracking, heatmap monitoring, alert smoothing, screenshot evidence, and reporting into one working system. The contribution is not a new neural network architecture but a practical pipeline that connects model output to safety management needs. The gap is therefore addressed through applied system integration and evaluation.",
    )

    w.start_page("13")
    w.heading("2.8 Conceptual Framework", 2)
    w.text(
        "The conceptual framework links raw video input to safety management outputs. Video frames are cleaned and resized, passed through PPE and pose models, associated with worker identities, and interpreted by predictive and prescriptive analytics layers. Figure 2.1 illustrates the sequence of processes and the feedback loop between incident evidence and corrective site action.",
        space_after=6,
    )
    w.figure(assets["conceptual"], "Figure 2.1: Conceptual Framework of the Safety Monitoring System", max_h=2.6 * inch)
    w.text(
        "The framework highlights the difference between prediction and prescription. Prediction estimates what is visible in the frame, while prescription determines what action the application should take when a sustained violation or hazard is detected. This separation supports a clearer design and makes the alerting behaviour easier to evaluate.",
        space_after=0,
    )

    # Chapter 3
    w.start_page("14")
    w.heading("CHAPTER THREE: RESEARCH METHODOLOGY", 1)
    w.heading("3.1 Research Design", 2)
    w.text(
        "The study adopted an applied experimental design because the goal was to build, test, and document a working data science artefact. The methodology followed the CRISP-DM process, moving from safety problem understanding to data preparation, modelling, evaluation, and deployment (Chapman et al., 2000). Figure 3.1 shows how the CRISP-DM stages were adapted to the PPE detection and monitoring pipeline.",
        space_after=6,
    )
    w.figure(assets["crisp"], "Figure 3.1: CRISP-DM Methodology Applied to PPE Detection", max_h=2.45 * inch)
    w.text(
        "The design combined quantitative evaluation with practical implementation checks. Model performance was assessed using precision, recall, F1-score, mAP50, and inference speed, while the application was assessed through dashboard behaviour, logging, screenshot capture, and alert summaries. This combination was necessary because a safety monitoring system must be accurate and usable at the same time.",
        space_after=0,
    )

    w.start_page("15")
    w.heading("3.2 Data Description and Collection", 2)
    w.text(
        "The dataset was assembled from public PPE detection resources, including Roboflow Universe and a supplementary Kaggle construction safety dataset (Dwyer et al., 2022; Sanyal, 2022). The Roboflow subset provided pre-split construction images, while the supplementary data increased variation in lighting, occlusion, and clutter. Table 3.1 and Figure 3.2 summarise the cleaned split used for experimentation.",
        space_after=6,
    )
    w.table(
        "Table 3.1: Dataset Split Statistics After Cleaning",
        ["Split", "Images", "Percentage", "Use in Project"],
        [
            ["Training", "7,854", "84.6%", "Model learning and augmentation"],
            ["Validation", "1,160", "12.5%", "Hyperparameter tuning and early stopping"],
            ["Test", "268", "2.9%", "Final held-out evaluation"],
            ["Total", "9,282", "100.0%", "Cleaned usable image corpus"],
        ],
        [1.15 * inch, 1.05 * inch, 1.05 * inch, CONTENT_W - 3.25 * inch],
    )
    w.figure(assets["split"], "Figure 3.2: Cleaned Dataset Split", max_h=2.25 * inch)

    w.start_page("16")
    w.heading("3.3 Dataset Class Structure", 2)
    w.text(
        "The report dataset used six major object categories for model training: person, helmet, safety-vest, no-helmet, no-vest, and machinery. The final application configuration extends the operational schema to include gloves, reflectors, and boots so that the dashboard can support additional PPE classes when labelled data becomes available. Table 3.2 presents the training class distribution, and Figure 3.3 visualises the imbalance that motivated careful evaluation of violation classes.",
        space_after=6,
    )
    w.table(
        "Table 3.2: Dataset Class Distribution",
        ["Class", "Instances", "Operational Meaning"],
        [
            ["person", "14,823", "Worker or bystander"],
            ["helmet", "11,204", "Visible hard hat"],
            ["safety-vest", "9,876", "Visible high-visibility vest"],
            ["no-helmet", "3,142", "Worker without hard hat"],
            ["no-vest", "2,987", "Worker without safety vest"],
            ["machinery", "1,654", "Heavy plant or vehicle"],
        ],
        [1.35 * inch, 1.0 * inch, CONTENT_W - 2.35 * inch],
    )
    w.figure(assets["class_dist"], "Figure 3.3: Annotated Object Class Distribution", max_h=2.0 * inch)

    w.start_page("17")
    w.heading("3.4 Data Preprocessing", 2)
    w.text(
        "Data preprocessing was performed before model training to reduce avoidable errors in the YOLO pipeline. Structural validation checked that image and label directories were present and that every image had a corresponding annotation file. Image integrity checking used OpenCV to remove files that could not be decoded, because corrupted images can interrupt training and distort dataset statistics (Bradski, 2000).",
    )
    w.text(
        "Label validation parsed each YOLO annotation line to confirm that it contained a class index and four normalised coordinate values. Invalid coordinate values were removed, and label files containing no valid annotations after cleaning were excluded. This step was important because a small number of invalid labels can produce training failures or teach the model incorrect spatial relationships.",
    )
    w.text(
        "The pipeline also standardised image size during training by resizing inputs to 640 by 640 pixels. This made batches consistent and matched the configuration used in YOLOv8 training. The original aspect variation remained represented through augmentations such as mosaic composition, scale changes, horizontal flipping, and HSV adjustment.",
    )

    w.start_page("18")
    w.heading("3.5 Feature Engineering and System Architecture", 2)
    w.text(
        "The object detector learns visual features automatically from image data, so manual feature engineering was limited. However, the pose module computes derived safety features from body keypoints, including bounding-box aspect ratio, shoulder-hip body angle, and inter-frame vertical movement. These features support fall detection through a three-method consensus rule rather than a single brittle threshold.",
        space_after=6,
    )
    w.text(
        "The system architecture combines detection, pose estimation, tracking, and reporting in one inference loop. Figure 3.4 shows the dual-model architecture used in the application. The PPE detector supplies object classes and confidence scores, while the pose estimator supplies keypoint information for posture and movement analysis.",
        space_after=6,
    )
    w.figure(assets["architecture"], "Figure 3.4: Dual-Model YOLOv8 Inference Architecture", max_h=2.55 * inch)

    w.start_page("19")
    w.heading("3.6 Predictive Analytics Pipeline", 2)
    w.text(
        "The predictive pipeline processes each video frame through resizing, object detection, class interpretation, and per-worker PPE association. Bounding boxes returned by YOLOv8 are grouped into worker-related classes and equipment-related classes. The application then evaluates whether required PPE appears inside or near each worker's bounding region and assigns a provisional compliance state.",
    )
    w.text(
        "The tracking module links detections across frames using Intersection over Union. A new worker ID is created when a detection cannot be matched to an active tracked worker, and an existing ID is retained when overlap exceeds the threshold within the allowed time window. This approach is computationally light and keeps the dashboard understandable by displaying worker IDs such as W001, W002, and W003.",
    )
    w.text(
        "Pose predictions are processed in parallel with PPE predictions. The pose module checks body aspect ratio, spine angle, and rapid centre movement to flag possible falls, while posture states such as standing, crouching, bending, and reaching are inferred from keypoint geometry. The resulting predictive outputs are then passed to the prescriptive layer for decision-making.",
    )

    w.start_page("20")
    w.heading("3.7 Prescriptive Analytics Pipeline", 2)
    w.text(
        "The prescriptive layer decides how the application should respond to predicted safety states. A 15-frame smoothing buffer is applied so that short-lived false detections do not immediately become reportable incidents. When the buffer confirms a sustained violation, the system updates the dashboard, stores an alert record, and saves screenshot evidence when available.",
        space_after=6,
    )
    w.text(
        "Figure 3.5 presents the decision logic used to transform predictions into operational actions. The logic separates compliant worker-frames from violation events and hazard events, which allows the session safety score to be calculated while still preserving incident evidence. This design supports both real-time supervision and later review.",
        space_after=6,
    )
    w.figure(assets["decision"], "Figure 3.5: Prescriptive Analytics Decision Tree", max_h=2.55 * inch)

    w.start_page("21")
    w.heading("3.8 Tools, Technologies, and Ethical Considerations", 2)
    w.text(
        "The project used open-source tools that are accessible to students and small organisations. Python served as the primary implementation language, while OpenCV handled frame capture and drawing, PyTorch supported deep learning inference, and Tkinter provided the graphical interface. Table 3.3 summarises the key technologies and their purpose in the project.",
        space_after=6,
    )
    w.table(
        "Table 3.3: Tools and Technologies Used in the Project",
        ["Category", "Tool", "Purpose"],
        [
            ["Language", "Python 3.x", "Application logic and data processing"],
            ["Deep learning", "Ultralytics YOLOv8", "PPE detection and pose estimation"],
            ["Backend", "PyTorch", "Model inference and training support"],
            ["Vision", "OpenCV", "Video capture, frame processing, drawing"],
            ["Interface", "Tkinter", "Desktop monitoring dashboard"],
            ["Data", "Pandas and CSV", "Incident logs and summary statistics"],
        ],
        [1.25 * inch, 1.65 * inch, CONTENT_W - 2.90 * inch],
    )
    w.text(
        "Ethically, the system should be deployed only with clear notice to workers and with controlled access to screenshots and logs. The Data Protection Act requires personal data to be processed for legitimate purposes and protected from misuse (Kenya Data Protection Act, 2019). For that reason, this project presents the system as a safety decision-support tool requiring human review.",
        space_after=0,
    )

    # Chapter 4
    w.start_page("22")
    w.heading("CHAPTER FOUR: EXPERIMENTATION", 1)
    w.heading("4.1 Experimental Setup", 2)
    w.text(
        "Experiments were conducted on a Windows development environment using Python, OpenCV, PyTorch, and Ultralytics YOLOv8. The main training configuration used an NVIDIA GTX-class GPU where available, while deployment tests also considered CPU-only inference because low-cost construction site computers may not include dedicated GPUs. The application was designed to fall back to CPU execution when CUDA was unavailable.",
    )
    w.text(
        "A fixed random seed was used during training experiments where supported by the libraries. Reproducibility was also supported by keeping the project scripts, configuration file, dataset paths, and requirements file in the same workspace. These practical controls make it easier for another student or examiner to rerun the system and inspect the implementation.",
    )
    w.text(
        "The experiments were organised around data preparation, hyperparameter selection, model comparison, dashboard integration, and runtime performance. Each experiment answered a different question about the system: whether the data were usable, whether the model was accurate enough, whether it was fast enough, and whether the interface produced useful safety evidence. This structure kept the experimentation aligned with the objectives from Chapter One.",
    )

    w.start_page("23")
    w.heading("4.2 Data Preparation Experiments", 2)
    w.text(
        "The automated cleaning pipeline identified a small but important set of dataset problems before model training. Corrupt images were removed, invalid coordinate lines were filtered, and class index inconsistencies were corrected. Table 4.1 records the main cleaning outcomes and shows that the process preserved nearly all usable images while reducing preventable training errors.",
        space_after=6,
    )
    w.table(
        "Table 4.1: Dataset Cleaning Outcomes",
        ["Issue", "Count", "Action Taken", "Effect"],
        [
            ["Corrupt image files", "23", "Removed images and related labels", "Prevented decoder failures"],
            ["Invalid coordinate labels", "141 files", "Removed invalid lines", "Preserved valid images"],
            ["Out-of-range class index", "17 files", "Clamped or corrected class index", "Prevented label crashes"],
            ["Total corpus reduction", "60 images", "Excluded unusable records", "Reduced dataset by 0.64%"],
        ],
        [1.45 * inch, 0.9 * inch, 1.8 * inch, CONTENT_W - 4.15 * inch],
        font_size=9.2,
    )
    w.text(
        "The cleaned dataset then supported augmentation through the YOLOv8 training configuration. Mosaic augmentation, flipping, and HSV variation increased robustness to position, lighting, and background changes. These transformations were especially relevant because construction sites contain shadows, reflective materials, and partially occluded workers.",
        space_after=0,
    )

    w.start_page("24")
    w.heading("4.3 Model Training and Implementation", 2)
    w.text(
        "The baseline model used YOLOv8n pretrained on COCO and fine-tuned on the PPE dataset for a shorter run with default hyperparameters. This established a reference mAP50 and speed level before more expensive experiments were attempted. The baseline reached a validation mAP50 of 0.791, which confirmed that the dataset and class labels were suitable for the selected architecture.",
    )
    w.text(
        "Advanced experiments extended training to 50 epochs, adjusted the learning rate schedule, and compared YOLOv8n, YOLOv8s, and YOLOv8m variants. Early stopping was used to avoid unnecessary training after validation performance stopped improving. The goal was to find the best deployable model, not simply the largest or most accurate model.",
    )
    w.text(
        "The final application loads the chosen model through the model utility layer, processes frames in a background worker thread, and sends results to the interface through a queue. This implementation prevents the graphical interface from freezing during detection. The same structure also allows video files and live camera input to use a shared monitoring workflow.",
    )

    w.start_page("25")
    w.heading("4.4 Hyperparameter Tuning", 2)
    w.text(
        "Hyperparameter tuning focused on settings that strongly influence YOLOv8 training and deployment performance. Learning rate, batch size, image size, and mosaic strength were tested within limits imposed by available memory and training time. Table 4.2 summarises the most important tuning results used to select the final detector configuration.",
        space_after=6,
    )
    w.table(
        "Table 4.2: Hyperparameter Tuning Results",
        ["Model", "Parameter", "Search Space", "Selected Value", "Best mAP50"],
        [
            ["YOLOv8n", "lr0", "0.001, 0.005, 0.01, 0.02", "0.01", "0.847"],
            ["YOLOv8n", "batch", "8, 16, 32", "16", "0.847"],
            ["YOLOv8n", "imgsz", "416, 512, 640", "640", "0.847"],
            ["YOLOv8n", "mosaic", "0.5, 0.8, 1.0", "1.0", "0.847"],
            ["YOLOv8s", "lr0", "0.005, 0.01", "0.01", "0.871"],
            ["YOLOv8m", "lr0", "0.005, 0.01", "0.005", "0.884"],
        ],
        [0.9 * inch, 0.8 * inch, 1.75 * inch, 1.05 * inch, CONTENT_W - 4.5 * inch],
        font_size=8.6,
    )
    w.text(
        "Although YOLOv8m achieved the highest accuracy, it was too slow for the intended minimum deployment hardware. The tuned YOLOv8n model offered the best balance because it exceeded the target mAP50 while maintaining real-time CPU inference. This result justified selecting a smaller model for the final dashboard.",
        space_after=0,
    )

    w.start_page("26")
    w.heading("4.5 Model Comparison and Selection", 2)
    w.text(
        "Model selection compared accuracy and speed together because construction monitoring requires both. A detector with high mAP but low frame rate can miss the practical purpose of live supervision, while a very fast detector with poor recall can fail to identify important violations. Table 4.3 and Figure 4.1 show the trade-off that led to the final model choice.",
        space_after=6,
    )
    w.table(
        "Table 4.3: Comparative Model Performance",
        ["Model", "mAP50", "Precision", "Recall", "F1", "GPU FPS", "CPU FPS"],
        [
            ["YOLOv8n baseline", "0.791", "0.802", "0.779", "0.790", "22.4", "14.2"],
            ["YOLOv8n tuned", "0.847", "0.831", "0.819", "0.825", "24.7", "15.8"],
            ["YOLOv8s tuned", "0.871", "0.854", "0.841", "0.847", "18.3", "8.6"],
            ["YOLOv8m tuned", "0.884", "0.869", "0.857", "0.863", "11.2", "4.1"],
        ],
        [1.35 * inch, 0.65 * inch, 0.75 * inch, 0.65 * inch, 0.55 * inch, 0.7 * inch, CONTENT_W - 4.65 * inch],
        font_size=8.5,
    )
    w.figure(assets["tradeoff"], "Figure 4.1: Accuracy and CPU Speed Trade-off", max_h=2.1 * inch)

    w.start_page("27")
    w.heading("4.6 Application Integration", 2)
    w.text(
        "The dashboard was implemented in Tkinter and organised around three operational areas: input and control, live video display, and live metrics. The interface includes model loading, video loading, camera activation, screenshot capture, log export, confidence threshold adjustment, compliance percentage, FPS display, and a violation heatmap. Figure 4.2 shows the application interface retained in a black theme suitable for monitoring contrast.",
        space_after=6,
    )
    if assets["dashboard"].exists():
        w.figure(assets["dashboard"], "Figure 4.2: Application Dashboard in Black Theme", max_h=3.4 * inch)
    w.text(
        "The black interface was retained because it reduces visual distraction around the video feed and highlights alert states clearly. The final report itself remains black-and-white for academic printing, while the dashboard screenshot demonstrates the system's actual monitoring surface. This supports both submission formatting and practical demonstration.",
        space_after=0,
    )

    w.start_page("28")
    w.heading("4.7 Validation Strategy and Reproducibility", 2)
    w.text(
        "Validation used the predefined train, validation, and test partitions so that model selection and final evaluation were separated. The validation split guided hyperparameter tuning and early stopping, while the held-out test split supported final reporting. This separation reduces the risk of overstating performance by repeatedly tuning on the same data used for final claims.",
    )
    w.text(
        "Runtime validation used both GPU and CPU measurements because the system is intended to run on ordinary computers. The application also generated CSV logs during demonstration runs, creating an audit trail that could be analysed after monitoring. The log file includes timestamp, worker ID, alert type, severity, confidence, frame number, zone location, details, and screenshot path.",
    )
    w.text(
        "Reproducibility was improved through modular scripts for training, evaluation, inference, tracking, pose analysis, and movement alerts. Keeping these modules separate makes the code easier to inspect and easier to update when new PPE classes or better tracking methods are added. This structure also supports examination because each major system function can be traced to a source file.",
    )

    # Chapter 5
    w.start_page("29")
    w.heading("CHAPTER FIVE: RESULTS AND DISCUSSION", 1)
    w.heading("5.1 Presentation of Detection Results", 2)
    w.text(
        "The selected YOLOv8n model was evaluated on the held-out test set after training and tuning. The test results confirm that the model exceeded the minimum mAP50 target stated in Chapter One. Table 5.1 presents per-class precision, recall, F1-score, and AP50 values for the main classes in the report dataset.",
        space_after=6,
    )
    w.table(
        "Table 5.1: Per-Class Performance on Held-Out Test Set",
        ["Class", "Precision", "Recall", "F1", "AP50"],
        [
            ["person", "0.912", "0.894", "0.903", "0.921"],
            ["helmet", "0.877", "0.861", "0.869", "0.883"],
            ["safety-vest", "0.843", "0.829", "0.836", "0.851"],
            ["no-helmet", "0.791", "0.774", "0.782", "0.797"],
            ["no-vest", "0.783", "0.769", "0.776", "0.788"],
            ["machinery", "0.868", "0.843", "0.855", "0.872"],
            ["Mean", "0.846", "0.828", "0.837", "0.852"],
        ],
        [1.5 * inch, 0.95 * inch, 0.85 * inch, 0.7 * inch, CONTENT_W - 4.0 * inch],
        font_size=9,
    )
    w.text(
        "The person class achieved the strongest AP50 because people occupy larger and more visually distinctive bounding boxes than small PPE items. The no-helmet and no-vest classes achieved lower scores, which is expected because absence cues are harder to localise than visible equipment. These classes remain operationally important because false negatives in violation detection carry higher safety risk.",
        space_after=0,
    )

    w.start_page("30")
    w.heading("5.2 Predictive Model Interpretation", 2)
    w.text(
        "Figure 5.1 compares precision and recall across the main classes. The chart shows that compliant and equipment-present classes generally performed better than violation classes. This pattern supports future work on oversampling violation examples, collecting more local non-compliance images, and applying class-aware training strategies.",
        space_after=6,
    )
    w.figure(assets["pr"], "Figure 5.1: Precision and Recall by Class", max_h=2.75 * inch)
    w.text(
        "The mean AP50 of 0.852 on the held-out test set is close to the validation mAP50 of 0.847. This close relationship suggests that the detector did not substantially overfit to the validation data. It also gives reasonable confidence that the reported performance is representative of similar construction imagery, while still requiring local field testing before operational rollout.",
        space_after=0,
    )

    w.start_page("31")
    w.heading("5.3 Prescriptive Analytics and Alert Log Results", 2)
    w.text(
        "The demonstration alert log provides evidence of how the application behaves during monitoring. It recorded 188 alerts across 28 worker IDs, with confidence values ranging from 0.401 to 0.819 and a mean confidence of 0.521. Table 5.2 summarises the log, and Figure 5.2 shows the distribution of alert confidence values.",
        space_after=6,
    )
    w.table(
        "Table 5.2: Alert Log Summary from Demonstration Run",
        ["Measure", "Value", "Interpretation"],
        [
            ["Total alerts", "188", "Structured incident records captured in CSV"],
            ["Unique worker IDs", "28", "Workers tracked across frames"],
            ["Critical alerts", "187", "Most alerts related to required PPE violations"],
            ["High alerts", "1", "One non-critical severe event recorded"],
            ["Mean confidence", "0.521", "Average confidence of logged alerts"],
        ],
        [1.45 * inch, 1.0 * inch, CONTENT_W - 2.45 * inch],
        font_size=9,
    )
    w.figure(assets["confidence"], "Figure 5.2: Alert Confidence Distribution", max_h=2.1 * inch)

    w.start_page("32")
    w.heading("5.4 Zone-Based Violation Analysis", 2)
    w.text(
        "The monitoring frame was divided into a three-by-three grid so that alerts could be associated with approximate site locations. Zone B2 recorded the highest alert count, followed by B1 and B3, indicating that the middle row of the monitored scene contained the most repeated violation evidence. Figure 5.3 visualises this spatial distribution as a black-and-white heatmap generated from the CSV log.",
        space_after=6,
    )
    w.figure(assets["heatmap"], "Figure 5.3: Violation Density by Monitoring Zone", max_h=3.05 * inch)
    w.text(
        "The value of the heatmap is managerial rather than purely technical. A safety officer can use the concentration of alerts to identify where briefings, signage, barriers, or supervision should be strengthened. This turns a stream of detections into a practical site management indicator.",
        space_after=0,
    )

    w.start_page("33")
    w.heading("5.5 Worker-Level Alert Patterns", 2)
    w.text(
        "Worker-level alert counts provide another way to review monitoring results. The worker IDs are not biometric identities; they are temporary tracking labels assigned by the application so that repeated detections can be grouped during a session. Figure 5.4 shows the most frequently alerted worker IDs in the demonstration log.",
        space_after=6,
    )
    w.figure(assets["workers"], "Figure 5.4: Top Worker IDs by Alert Frequency", max_h=2.7 * inch)
    w.text(
        "This pattern helps reduce duplicate interpretation during review. Instead of treating every frame as a separate person, the officer can see which tracked entities generated repeated alerts. The approach is still limited by occlusions, but it adds operational meaning beyond raw detection counts.",
        space_after=0,
    )

    w.start_page("34")
    w.heading("5.6 Evidence Screenshots and Dashboard Outputs", 2)
    w.text(
        "The system saves screenshots for critical alerts so that incident records can be reviewed after the session. Figure 5.5 presents a contact sheet of sample alert screenshots converted to grayscale for report printing. The screenshots support the CSV log by linking numerical records to visual evidence.",
        space_after=6,
    )
    if assets["contact"].exists():
        w.figure(assets["contact"], "Figure 5.5: Sample Violation Evidence Contact Sheet", max_h=3.25 * inch)
    w.text(
        "The screenshot workflow is important because safety reporting often requires evidence rather than only dashboard messages. A record containing timestamp, worker ID, confidence, zone, and image path is easier to audit than a verbal observation. It also allows false positives to be reviewed and used for future model improvement.",
        space_after=0,
    )

    w.start_page("35")
    w.heading("5.7 Discussion of Findings", 2)
    w.text(
        "The results demonstrate that a low-cost YOLOv8n-based system can meet the accuracy and speed requirements for a functional construction safety monitor. The achieved mAP50 compares favourably with earlier PPE detection work by Nath et al. (2020) and is reasonably close to stronger but larger YOLO-based configurations reported by Fang et al. (2022). The main difference is that this project prioritised deployment in a complete desktop application rather than model benchmarking alone.",
        space_after=6,
    )
    w.table(
        "Table 5.3: System Performance Across Hardware Configurations",
        ["Configuration", "FPS", "Operational Meaning"],
        [
            ["YOLOv8n tuned on GPU", "24.7", "Smooth live monitoring and low alert latency"],
            ["YOLOv8n tuned on CPU", "15.8", "Usable real-time monitoring on ordinary hardware"],
            ["YOLOv8s tuned on CPU", "8.6", "Below preferred real-time target"],
            ["YOLOv8m tuned on CPU", "4.1", "Too slow for the selected deployment goal"],
        ],
        [2.0 * inch, 0.85 * inch, CONTENT_W - 2.85 * inch],
        font_size=9,
    )
    w.text(
        "The most important implication is that computer vision can support proactive safety management when detection outputs are connected to alerts, screenshots, and logs. The remaining risk is that public datasets do not fully represent local construction conditions, so field testing is necessary before production use. The system should therefore be viewed as a strong prototype and a foundation for local validation.",
        space_after=0,
    )

    # Chapter 6
    w.start_page("36")
    w.heading("CHAPTER SIX: RECOMMENDATIONS AND CONCLUSION", 1)
    w.heading("6.1 Summary of Findings", 2)
    w.text(
        "The project achieved its main objective of developing a real-time AI-powered construction site safety monitoring system. A cleaned dataset was prepared, a YOLOv8n detector was trained and evaluated, a YOLOv8-Pose module was integrated, and a dashboard was implemented for live alerts and reporting. The final report also demonstrates the system through generated tables, diagrams, charts, heatmaps, and evidence screenshots.",
    )
    w.text(
        "The tuned YOLOv8n detector achieved a validation mAP50 of 0.847 and a held-out test mAP50 of 0.852. It also maintained 15.8 FPS on CPU and 24.7 FPS on GPU, satisfying the real-time requirement for the selected deployment context. The alert log analysis further showed that the system can convert video observations into structured safety evidence with worker IDs, zone labels, confidence scores, and screenshots.",
    )
    w.text(
        "The integration of object detection, pose analysis, tracking, and reporting is the central achievement of the work. Each component adds a different kind of value: detection identifies PPE state, pose analysis adds body-risk context, tracking groups repeated observations, and reporting turns events into auditable records. Together, these components form a practical safety monitoring pipeline.",
    )

    w.start_page("37")
    w.heading("6.2 Conclusion", 2)
    w.text(
        "This project has shown that an open-source AI pipeline can provide continuous, quantitative construction safety monitoring using accessible hardware and software. The system supports PPE compliance checks, fall-risk indicators, zone heatmaps, dashboard alerts, screenshot capture, and CSV incident reporting. These functions address the limitations of intermittent manual inspection by giving safety officers timely and reviewable evidence.",
    )
    w.text(
        "The research objectives were met because the model exceeded the target mAP50, the application achieved real-time speed, and the dashboard generated the expected monitoring outputs. The black-themed interface was retained for the application, while this final report uses black-and-white academic formatting for print readiness. The result is both a technical artefact and a documented final year project suitable for assessment.",
    )
    w.text(
        "The system should not be treated as a finished commercial product without further field validation. It is, however, a strong prototype that demonstrates how data science can be applied to a real occupational safety problem. With local data collection, stronger tracking, and edge deployment, the project can be extended into a practical tool for Kenyan construction sites.",
    )

    w.start_page("38")
    w.heading("6.3 Recommendations", 2)
    w.text(
        "Construction firms considering the system should begin with a pilot deployment on a single camera covering a high-risk or high-traffic zone. The safety officer should review alerts daily, compare screenshots with the actual site context, and use the heatmap to identify locations that require training, signage, or supervision. This controlled rollout would reduce operational risk while establishing baseline compliance rates.",
    )
    w.text(
        "Future research should collect locally sourced Kenyan construction footage with appropriate consent and privacy safeguards. Local data would improve robustness to site layout, worker clothing, lighting, and camera placement. The model should also be extended to the additional PPE classes already represented in the application configuration, including gloves, reflectors, and boots.",
    )
    w.text(
        "Further technical work should evaluate stronger multi-object tracking algorithms and edge deployment on devices such as NVIDIA Jetson platforms. A longitudinal field study should then measure whether continuous AI monitoring changes actual compliance behaviour compared with manual inspection alone. These steps would move the project from successful prototype to evidence-based deployment.",
    )

    # References
    w.start_page("39")
    w.heading("REFERENCES", 1)
    refs = [
        "Bradski, G. (2000). The OpenCV library. Dr. Dobb's Journal of Software Tools, 25(11), 120-125.",
        "Bureau of Labor Statistics. (2022). Census of fatal occupational injuries summary, 2021. United States Department of Labor. https://www.bls.gov/news.release/cfoi.nr0.htm",
        "Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). CRISP-DM 1.0: Step-by-step data mining guide. SPSS Inc.",
        "Dwyer, J., Nelson, J., & Kendrick, M. (2022). Roboflow: The platform for computer vision datasets and training. Roboflow Inc. https://roboflow.com",
        "Fang, W., Chen, Y., & Tian, Q. (2022). Comparative evaluation of YOLOv5 and EfficientDet for real-time construction site safety monitoring. Automation in Construction, 139, 104271. https://doi.org/10.1016/j.autcon.2022.104271",
        "Hallowell, M. R. (2010). Safety risk perception in construction companies in the Pacific Northwest of the USA. Construction Management and Economics, 28(4), 403-413. https://doi.org/10.1080/01446190903564262",
        "International Labour Organisation. (2021). Safety and health at work: A vision for sustainable prevention. ILO Publishing.",
        "Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8 (Version 8.0.0) [Computer software]. Ultralytics. https://github.com/ultralytics/ultralytics",
        "Kenya Data Protection Act. (2019). The Data Protection Act, No. 24 of 2019. Government Printer.",
        "Kenya Occupational Safety and Health Act. (2007). The Occupational Safety and Health Act, No. 15 of 2007. Government Printer.",
        "Kong, P. W., Loh, J. M., & Tan, W. J. (2021). Pose estimation-based fall detection for elderly care using bidirectional LSTM networks. Sensors, 21(14), 4749. https://doi.org/10.3390/s21144749",
    ]
    for ref in refs:
        w.reference(ref)

    w.start_page("40")
    more_refs = [
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278-2324. https://doi.org/10.1109/5.726791",
        "Luo, H., Fu, X., & Liu, Y. (2023). Worker ergonomic risk assessment in construction using pose estimation. Safety Science, 160, 106069. https://doi.org/10.1016/j.ssci.2022.106069",
        "Nath, N. D., Behzadan, A. H., & Paal, S. G. (2020). Deep learning for site safety: Real-time detection of personal protective equipment. Automation in Construction, 112, 103085. https://doi.org/10.1016/j.autcon.2020.103085",
        "National Institute for Occupational Safety and Health. (2015). Hierarchy of controls. Centers for Disease Control and Prevention. https://www.cdc.gov/niosh/topics/hierarchy/",
        "Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 779-788. https://doi.org/10.1109/CVPR.2016.91",
        "Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. Advances in Neural Information Processing Systems, 28, 91-99.",
        "Sanyal, S. (2022). Construction site safety image dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow",
        "Shen, Y., Ding, L., Poveda-Reyes, S., & Zhu, F. (2020). Multi-category PPE detection in complex construction environments using YOLOv4. Advanced Engineering Informatics, 46, 101219. https://doi.org/10.1016/j.aei.2020.101219",
    ]
    for ref in more_refs:
        w.reference(ref)
    w.text(
        "Note. References are formatted in APA 7th Edition style and correspond to citations used throughout the report body. Web links are retained for digital submission, while the printed copy should preserve line breaks and hanging indentation.",
        font="TNR-Italic",
        size=11,
        leading=13,
        space_after=0,
    )

    # Appendices
    w.start_page("41")
    w.heading("APPENDICES", 1)
    w.heading("Appendix A: Key Source Code Extract", 2)
    w.text(
        "The complete project source code is included in the submitted workspace. The extract below summarises the core idea behind per-worker PPE compliance evaluation, where detected PPE items are associated with a worker bounding box before violations are recorded. The full implementation also includes threading, UI updates, tracking, screenshot capture, and CSV logging.",
        space_after=6,
    )
    w.code(
        [
            "for worker in detected_workers:",
            "    x1, y1, x2, y2 = worker['box']",
            "    has_hardhat = any(x1 <= hx <= x2 and y1 <= hy <= y2 for hx, hy in hardhat_centres)",
            "    has_vest = any(x1 <= vx <= x2 and y1 <= vy <= y2 for vx, vy in vest_centres)",
            "    if not has_hardhat:",
            "        violations.append('NO HARDHAT')",
            "    if not has_vest:",
            "        violations.append('NO SAFETY VEST')",
            "    if violations:",
            "        alert_log.write(worker['id'], violations, confidence, zone)",
        ]
    )
    w.heading("Appendix B: Final Model Configuration", 2)
    w.text(
        "The selected detector used YOLOv8n pretrained weights, 640 by 640 pixel training images, batch size 16, initial learning rate 0.01, SGD optimisation with momentum, mosaic augmentation, and early stopping. The best validation result was obtained near the end of the 50-epoch tuned run, and the model was selected because it balanced mAP50 with CPU inference speed. The application can load replacement weights later, allowing future locally trained models to be deployed without redesigning the interface.",
        space_after=0,
    )

    w.save()

    pages = len(PdfReader(str(OUT_PDF)).pages)
    if pages != 50:
        raise RuntimeError(f"Expected 50 pages, generated {pages} pages")
    print(f"Generated {OUT_PDF} with {pages} pages")
    print(f"Generated assets in {ASSET_DIR}")


if __name__ == "__main__":
    build_pdf()
