"""
app.py — Construction Site Safety Monitor v2.
"""

import os
import sys
import pandas as pd
import queue
import threading
import time
import csv
from datetime import datetime
from pathlib import Path
import tkinter as tk
from ctypes import windll
from tkinter import filedialog, messagebox

import cv2
try:
    import pyttsx3
    HAS_VOICE = True
except ImportError:
    HAS_VOICE = False

from PIL import Image, ImageTk

from config import (
    ensure_dirs,
    LOG_DIR,
    SCREENSHOT_DIR,
    WEIGHTS_DIR,
    CLASS_NAMES,
    VIOLATION_CLASS_IDS,
    IMGSZ,
    FRAME_SKIP,
    ALERT_INTERVAL,
    RESTRICTED_ZONE,
)
from model_utils import load_yolo, resolve_model_path
from run_inference import overlay_violation
from theme import (
    BG_WINDOW,
    BG_SIDEBAR,
    BG_PANEL,
    BG_CARD,
    BG_BORDER,
    BG_CANVAS,
    TEXT_MAIN,
    TEXT_MUTED,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_YELLOW,
    ACCENT_RED,
    ACCENT_GREY,
    SAFE_COLOR,
    MEDIUM_COLOR,
    HIGH_COLOR,
    CRITICAL_COLOR,
    IDLE_COLOR,
    FONT_TITLE,
    FONT_HEADER,
    FONT_BODY,
    FONT_SMALL,
    FONT_MONO,
    SPACING,
)
from tracker_integration import SafetyTracker
from ui_components import StatCard, AlertBanner, PillButton, SeverityBadge, ComplianceBar, LoadingOverlay

VIDEO_WIDTH = 860
VIDEO_HEIGHT = 540
MAX_LOG_LINES = 200
HEATMAP_ROWS = 3
HEATMAP_COLS = 3
HEATMAP_FADE_SECONDS = 10.0

class SafetyMonitorApp:
    def __init__(self, root: tk.Tk):
        # Windows High DPI awareness
        try:
            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.root = root
        self.root.title("Construction Site Safety Monitor")
        self.root.configure(bg=BG_WINDOW)
        self.root.minsize(1280, 800)
        try:
            self.root.state("zoomed")
        except Exception:
            pass

        ensure_dirs()

        self.result_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.video_ended_event = threading.Event()
        self.worker_thread = None

        self.safety_tracker = None # Replaced self.model with SafetyTracker
        self.cap = None
        self.video_image_id = None
        self.running = False
        self.dynamic_skip = FRAME_SKIP
        self.frame_id = 0
        self.log_rows = []
        self.fps = 0.0
        self.last_alert_time = 0.0
        self.session_start = time.time()
        self.conf_threshold = 0.4 # Default confidence threshold
        self.current_frame = None
        self._tk_image = None # Persistent reference to prevent GC
        self.zone_timestamps = {i: 0.0 for i in range(HEATMAP_ROWS * HEATMAP_COLS)}
        self.compliance_history = []
        self.compliance_pct = 100.0
        self.sound_enabled = tk.BooleanVar(value=True)
        self.voice_enabled = tk.BooleanVar(value=True)
        self.presentation_mode = False
        self.after_id = None

        self._build_ui()
        self._log("System initialized.")
        self._update_heatmap()
        self._update_violation_overview() # Start periodic update for records

    def _build_ui(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = tk.Frame(self.root, bg=BG_PANEL, bd=0)
        header.grid(row=0, column=0, columnspan=3, sticky="ew")
        tk.Label(header, text="SITE SAFETY MONITOR", bg=BG_PANEL, fg=ACCENT_BLUE, font=FONT_TITLE).pack(side="left", padx=SPACING * 2, pady=SPACING)
        
        self.pres_btn = PillButton(header, text="ENTER PRESENTATION MODE", command=self.toggle_presentation_mode, bg_color=ACCENT_GREY, font=FONT_SMALL)
        self.pres_btn.pack(side="right", padx=SPACING * 2, pady=SPACING)
        tk.Label(header, text="Real-time PPE detection and compliance heatmap", bg=BG_PANEL, fg=TEXT_MUTED, font=FONT_BODY).pack(side="right")

        self.sidebar_left = tk.Frame(self.root, bg=BG_SIDEBAR, width=280)
        self.sidebar_left.grid(row=1, column=0, sticky="nsw")
        self.sidebar_left.grid_propagate(False)

        main_frame = tk.Frame(self.root, bg=BG_WINDOW)
        main_frame.grid(row=1, column=1, sticky="nsew", padx=(0, SPACING), pady=SPACING)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=1)

        self.sidebar_right = tk.Frame(self.root, bg=BG_SIDEBAR, width=320)
        self.sidebar_right.grid(row=1, column=2, sticky="nse")
        self.sidebar_right.grid_propagate(False)

        self._build_left_sidebar(self.sidebar_left)
        self._build_center_panel(main_frame)
        self._build_right_sidebar(self.sidebar_right)
        self._build_bottom_console()

    def _build_left_sidebar(self, parent):
        section = tk.Label(parent, text="INPUT & CONTROL", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_HEADER)
        section.pack(anchor="w", padx=SPACING, pady=(SPACING, SPACING // 2))

        buttons = [
            ("Load Model", self.load_model, ACCENT_BLUE),
            ("Load Video", self.load_video, ACCENT_ORANGE),
            ("Live Camera", self.start_camera, ACCENT_GREEN),
            ("Save Screenshot", self.save_screenshot, ACCENT_BLUE),
            ("Export Log", self.save_log, ACCENT_ORANGE),
        ]
        for text, command, color in buttons:
            btn = PillButton(parent, text=text, command=command, bg_color=color, fg_color=TEXT_MAIN)
            btn.pack(fill="x", padx=SPACING, pady=6)

        self.detect_button = PillButton(parent, text="START MONITOR", command=self.toggle_detection, bg_color=CRITICAL_COLOR, fg_color=TEXT_MAIN)
        self.detect_button.pack(fill="x", padx=SPACING, pady=(SPACING * 2, 6))

        tk.Checkbutton(parent, text="Enable Sound Alerts", variable=self.sound_enabled, bg=BG_SIDEBAR, fg=TEXT_MAIN, selectcolor=BG_PANEL, activebackground=BG_SIDEBAR, activeforeground=ACCENT_BLUE, font=FONT_SMALL).pack(anchor="w", padx=SPACING, pady=5)
        tk.Checkbutton(parent, text="Enable Voice Alerts", variable=self.voice_enabled, bg=BG_SIDEBAR, fg=TEXT_MAIN, selectcolor=BG_PANEL, activebackground=BG_SIDEBAR, activeforeground=ACCENT_BLUE, font=FONT_SMALL).pack(anchor="w", padx=SPACING, pady=5)

        slider_label = tk.Label(parent, text="Confidence", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_SMALL)
        slider_label.pack(anchor="w", padx=SPACING, pady=(SPACING, 0))
        self.confidence_slider = tk.Scale(parent, from_=0.1, to=1.0, resolution=0.05, orient="horizontal", bg=BG_SIDEBAR, fg=TEXT_MAIN, troughcolor=BG_CARD, highlightthickness=0, borderwidth=0, activebackground=ACCENT_BLUE, length=240)
        self.confidence_slider.set(self.conf_threshold)
        self.confidence_slider.pack(padx=SPACING, pady=(4, SPACING))

        save_button = PillButton(parent, text="Apply Settings", command=self._apply_settings, bg_color=ACCENT_BLUE, fg_color=TEXT_MAIN)
        save_button.pack(fill="x", padx=SPACING, pady=6)

    def _build_center_panel(self, parent):
        display_frame = tk.Frame(parent, bg=BG_PANEL, bd=0)
        display_frame.grid(row=0, column=0, sticky="nsew")
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)

        self.video_canvas = tk.Canvas(display_frame, width=VIDEO_WIDTH, height=VIDEO_HEIGHT, bg="black", highlightthickness=2, highlightbackground=ACCENT_BLUE)
        self.video_canvas.grid(row=0, column=0, sticky="nsew")
        self.video_image_id = self.video_canvas.create_image(0, 0, anchor="nw")

        self.status_banner = AlertBanner(display_frame, text="SYSTEM IDLE", bg_color=IDLE_COLOR)
        self.status_banner.grid(row=1, column=0, sticky="ew", pady=(SPACING, 0))

    def _build_right_sidebar(self, parent):
        header = tk.Label(parent, text="LIVE METRICS", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_HEADER)
        header.pack(anchor="w", padx=SPACING, pady=(SPACING, SPACING // 2))

        self.severity_badge = SeverityBadge(parent, text="IDLE", color=IDLE_COLOR)
        self.severity_badge.pack(padx=SPACING, pady=(0, SPACING))

        self.violations_card = StatCard(parent, "Active Violations", "0", ACCENT_RED)
        self.violations_card.pack(fill="x", padx=SPACING, pady=6)
        self.compliance_card = StatCard(parent, "Safety Compliance", "100%", SAFE_COLOR)
        self.compliance_card.pack(fill="x", padx=SPACING, pady=6)
        self.compliance_bar = ComplianceBar(parent, percentage=100.0)
        self.compliance_bar.pack(fill="x", padx=SPACING, pady=(0, SPACING))
        self.fps_card = StatCard(parent, "Engine Speed", "0.0 FPS", ACCENT_BLUE)
        self.fps_card.pack(fill="x", padx=SPACING, pady=6)

        graph_label = tk.Label(parent, text="Compliance Trend", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_SMALL)
        graph_label.pack(anchor="w", padx=SPACING, pady=(SPACING, 4))
        self.graph_canvas = tk.Canvas(parent, width=280, height=120, bg=BG_CANVAS, highlightthickness=1, highlightbackground=BG_BORDER)
        self.graph_canvas.pack(padx=SPACING, pady=(0, SPACING))

        heat_label = tk.Label(parent, text="Violation Heatmap", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_SMALL)
        heat_label.pack(anchor="w", padx=SPACING, pady=(0, 4))
        self.heatmap_canvas = tk.Canvas(parent, width=280, height=180, bg=BG_CANVAS, highlightthickness=1, highlightbackground=BG_BORDER)
        self.heatmap_canvas.pack(padx=SPACING, pady=(0, SPACING))
        self._build_heatmap_cells()

        # New: Site Records Overview
        records_label = tk.Label(parent, text="SITE RECORDS", bg=BG_SIDEBAR, fg=TEXT_MAIN, font=FONT_HEADER)
        records_label.pack(anchor="w", padx=SPACING, pady=(SPACING, 4))
        self.total_incidents_card = StatCard(parent, "Total Incidents", "0", ACCENT_ORANGE)
        self.total_incidents_card.pack(fill="x", padx=SPACING, pady=6)
        
        self.recent_violations_text = tk.Text(parent, bg=BG_CANVAS, fg=TEXT_MUTED, font=FONT_SMALL, height=8, wrap="word", highlightthickness=1, highlightbackground=BG_BORDER)
        self.recent_violations_text.pack(fill="x", padx=SPACING, pady=(0, SPACING))
        self.recent_violations_text.configure(state="disabled")
    def _build_bottom_console(self):
        console_frame = tk.Frame(self.root, bg=BG_PANEL, bd=0)
        console_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=SPACING, pady=(0, SPACING))
        console_frame.columnconfigure(0, weight=1)

        self.console = tk.Text(console_frame, bg="#020617", fg=ACCENT_GREEN, font=FONT_MONO, height=8, bd=0, highlightthickness=1, highlightbackground=BG_BORDER)
        self.console.grid(row=0, column=0, sticky="ew")
        self.console.configure(state="disabled")

    def _apply_settings(self):
        self.conf_threshold = self.confidence_slider.get()
        self._log(f"Confidence threshold set to {self.conf_threshold:.2f}")

    def _build_heatmap_cells(self):
        self.heatmap_cells = []
        pad = 8
        cell_w = (280 - pad * 4) / HEATMAP_COLS
        cell_h = (180 - pad * 4) / HEATMAP_ROWS
        for row in range(HEATMAP_ROWS):
            for col in range(HEATMAP_COLS):
                x1 = pad + col * (cell_w + pad)
                y1 = pad + row * (cell_h + pad)
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                rect = self.heatmap_canvas.create_rectangle(x1, y1, x2, y2, fill="#111827", outline=BG_BORDER, width=1)
                self.heatmap_cells.append(rect)

    def load_model(self):
        path = filedialog.askopenfilename(title="Select YOLO Model", filetypes=[("YOLO Weights", "*.pt")])
        if not path:
            return
        self._init_tracker_async(Path(path))

    def _init_tracker_async(self, ppe_path, pose_path=Path("yolov8n-pose.pt"), callback=None):
        """Asynchronously initialize the SafetyTracker to keep UI responsive."""
        overlay = LoadingOverlay(self.root, f"Loading: {ppe_path.name}")
        
        def _load():
            try:
                # Heavy model loading happens here
                tracker = SafetyTracker(ppe_path, pose_path, LOG_DIR)
                def _success():
                    self.safety_tracker = tracker
                    self._log(f"Loaded model: {ppe_path.name}")
                    if callback:
                        callback()
                self.root.after(0, _success)
            except Exception as exc:
                def _fail():
                    messagebox.showerror("Tracker Init Error", str(exc))
                    self._log(f"Failed to initialize SafetyTracker: {exc}")
                self.root.after(0, _fail)
            finally:
                self.root.after(0, overlay.close)

        threading.Thread(target=_load, daemon=True).start()

    def load_video(self):
        path = filedialog.askopenfilename(title="Select Video", filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if path:
            self._open_source(path)

    def start_camera(self):
        self._open_source(0)

    def save_screenshot(self):
        if self.current_frame is None:
            messagebox.showinfo("Screenshot", "No frame available to save.")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = SCREENSHOT_DIR / f"screenshot_{ts}.png"
        try:
            rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.save(path)
            self._log(f"Screenshot saved: {path.name}")
            messagebox.showinfo("Screenshot", f"Saved to {path}")
        except Exception as exc:
            messagebox.showerror("Screenshot Error", str(exc))
            self._log(f"Screenshot failed: {exc}")

    def save_log(self):
        if not self.log_rows:
            messagebox.showinfo("Save Log", "No violations logged yet.")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = LOG_DIR / f"violations_{ts}.csv"
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "frame", "class_id", "class_name", "confidence"])
                writer.writerows(self.log_rows)
            # Clear memory after successful save
            self.log_rows = []
            self._log(f"Saved log: {path.name}")
            messagebox.showinfo("Save Log", f"Saved to {path}")
        except Exception as exc:
            messagebox.showerror("Save Log Error", str(exc))
            self._log(f"Save log failed: {exc}")

    def _open_source(self, src):
        self._stop_detection()
        self._release_capture()

        if isinstance(src, int) and os.name == "nt":
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(str(src))

        if isinstance(src, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Source Error", "Unable to open video source.")
            self._release_capture()
            return

        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Source Error", "Unable to read from the selected source.")
            self._release_capture()
            return

        self._display_frame(frame)
        self._log(f"Source opened: {src}")

    def toggle_detection(self):
        if self.running:
            self._stop_detection()
        else:
            self._start_detection()

    def _start_detection(self):
        if self.cap is None:
            messagebox.showwarning("Start Monitor", "Please load a video or camera source first.")
            return

        if self.safety_tracker is None:
            model_path = resolve_model_path(None)
            # Pass callback to continue detection after loading
            self._init_tracker_async(Path(model_path), callback=self._start_detection)
            return

        self.running = True
        self.stop_event.clear()
        self.video_ended_event.clear()
        self.session_start = time.time()
        self.detect_button.config(text="STOP MONITOR", bg=ACCENT_RED)
        self.status_banner.update("MONITORING", ACCENT_YELLOW)

        self.worker_thread = threading.Thread(target=self._worker_process, daemon=True)
        self.worker_thread.start()
        self.after_id = self.root.after(10, self._loop)

    def _stop_detection(self):
        if not self.running: return
        self.running = False
        session_stats = self.safety_tracker.movement_alerts.get_session_stats() if self.safety_tracker else None
        self.stop_event.set()
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        
        self.detect_button.config(text="START MONITOR", bg=CRITICAL_COLOR)
        self.status_banner.update("SYSTEM IDLE", IDLE_COLOR)
        
        if session_stats:
            self._show_session_summary(session_stats)

    def toggle_presentation_mode(self):
        """Hides/Shows sidebars to maximize video feed."""
        self.presentation_mode = not self.presentation_mode
        if self.presentation_mode:
            self.sidebar_left.grid_remove()
            self.sidebar_right.grid_remove()
            self.pres_btn.config(text="EXIT PRESENTATION MODE", bg=ACCENT_BLUE)
        else:
            self.sidebar_left.grid()
            self.sidebar_right.grid()
            self.pres_btn.config(text="ENTER PRESENTATION MODE", bg=ACCENT_GREY)

    def _show_session_summary(self, stats):
        """Displays a professional summary window for the presentation."""
        summary_win = tk.Toplevel(self.root)
        summary_win.title("Session Safety Report")
        summary_win.geometry("500x450")
        summary_win.configure(bg=BG_PANEL)
        summary_win.transient(self.root)
        
        tk.Label(summary_win, text="SESSION SAFETY SUMMARY", bg=BG_PANEL, fg=ACCENT_BLUE, font=FONT_HEADER).pack(pady=20)
        
        safety_score = stats.get('safety_score', 100.0)
        score_color = ACCENT_GREEN if safety_score > 90 else ACCENT_ORANGE if safety_score > 70 else ACCENT_RED
        
        tk.Label(summary_win, text=f"Overall Safety Score: {safety_score:.1f}%", bg=BG_PANEL, fg=score_color, font=FONT_HEADER).pack(pady=(0, 10))

        main_stats = f"Total Incidents Logged: {stats['total']}\nCritical Violations: {stats['critical']}\nMost Frequent Issue: {stats['top_violation']}"
        tk.Label(summary_win, text=main_stats, bg=BG_PANEL, fg=TEXT_MAIN, font=FONT_BODY, justify="left").pack(padx=30, pady=10)
        
        tk.Label(summary_win, text="Breakdown by Type:", bg=BG_PANEL, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w", padx=30)
        
        breakdown_text = tk.Text(summary_win, bg=BG_CANVAS, fg=ACCENT_GREEN, font=FONT_MONO, height=8, bd=0, padx=10, pady=10)
        breakdown_text.pack(padx=30, pady=10, fill="both", expand=True)
        
        for v_type, count in stats['breakdown'].items():
            breakdown_text.insert("end", f" • {v_type:<30} : {count}\n")
        breakdown_text.configure(state="disabled")

        # Snapshot Gallery Section
        if stats.get('snapshots'):
            tk.Label(summary_win, text="CRITICAL VIOLATION SNAPSHOTS", bg=BG_PANEL, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w", padx=30, pady=(10, 0))
            snap_container = tk.Frame(summary_win, bg=BG_PANEL)
            snap_container.pack(fill="x", padx=30, pady=10)
            
            summary_win.snap_refs = [] # Keep references to prevent GC
            for path in stats['snapshots']:
                try:
                    img = Image.open(path)
                    img.thumbnail((120, 120))
                    photo = ImageTk.PhotoImage(img)
                    summary_win.snap_refs.append(photo)
                    
                    lbl = tk.Label(snap_container, image=photo, bg=BG_CANVAS, highlightthickness=1, highlightbackground=ACCENT_RED)
                    lbl.pack(side="left", padx=5)
                except Exception:
                    continue
        
        btn_frame = tk.Frame(summary_win, bg=BG_PANEL)
        btn_frame.pack(pady=20)

        PillButton(btn_frame, text="EXPORT REPORT (TXT)", command=lambda: self._export_session_report(stats), bg_color=ACCENT_BLUE).pack(side="left", padx=10)
        PillButton(btn_frame, text="CLOSE REPORT", command=summary_win.destroy, bg_color=ACCENT_GREY).pack(side="left", padx=10)

    def _export_session_report(self, stats):
        """Generates and saves a text-based report of the session statistics."""
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        default_name = f"safety_report_{ts}.txt"
        path = filedialog.asksaveasfilename(
            title="Export Session Report",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Text Files", "*.txt")]
        )
        if not path:
            return

        try:
            report = [
                "=" * 50,
                "CONSTRUCTION SITE SAFETY SESSION REPORT",
                f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "=" * 50,
                "",
                f"Overall Safety Score   : {stats.get('safety_score', 100.0):.1f}%",
                f"Total Incidents Logged  : {stats['total']}",
                f"Critical Violations     : {stats['critical']}",
                f"Most Frequent Issue     : {stats['top_violation']}",
                "",
                "CRITICAL WORKERS INVOLVED:",
                "-" * 26,
                ", ".join(stats.get('critical_workers', [])) if stats.get('critical_workers') else "None",
                "",
                "VIOLATION BREAKDOWN:",
                "-" * 20
            ]
            for v_type, count in stats.get('breakdown', {}).items():
                report.append(f" • {v_type:<30} : {count}")
            
            report.append("\n" + "=" * 50)
            
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(report))
            
            self._log(f"Session report exported: {Path(path).name}")
            messagebox.showinfo("Export Success", f"Report successfully saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export report: {e}")

    def _worker_process(self):
        dynamic_skip = 1
        last_perf_check = time.time()
        while not self.stop_event.is_set() and self.cap is not None:
            try:
                read_start = time.time()
                frame = None
                for _ in range(dynamic_skip):
                    if self.cap is None:
                        break
                    ret, frame = self.cap.read()
                    if not ret:
                        self.video_ended_event.set()
                        return

                if frame is None:
                    continue

                # Resize for processing speed
                proc_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                
                # Process using the new SafetyTracker
                annotated, alerts, stats = self.safety_tracker.process_frame(proc_frame, self.conf_threshold)

                # Calculate metrics
                v_count = stats['violation_count']
                if v_count > 5: severity = "CRITICAL"
                elif v_count > 2: severity = "HIGH"
                elif v_count > 0: severity = "MEDIUM"
                else: severity = "SAFE"

                total = stats['total_workers']
                safe = stats['safe_workers']
                compliance_pct = (safe / total * 100.0) if total > 0 else 100.0

                elapsed = max(1e-6, time.time() - read_start)
                fps = 1.0 / elapsed

                if time.time() - last_perf_check > 2.0:
                    if fps < 10.0:
                        dynamic_skip = min(4, dynamic_skip + 1)
                    elif fps > 20.0:
                        dynamic_skip = max(1, dynamic_skip - 1)
                    last_perf_check = time.time()

                payload = (
                    annotated,
                    severity,
                    alerts,
                    stats,
                    compliance_pct,
                    fps,
                )
                if self.result_queue.full():
                    try:
                        self.result_queue.get_nowait()
                    except Exception:
                        pass
                self.result_queue.put(payload)
                self.frame_id += 1
            except Exception as exc:
                error_message = f"Worker error: {exc}"
                print(error_message)
                try:
                    if hasattr(self, 'result_queue') and not self.result_queue.full():
                        self.result_queue.put(("ERROR", error_message))
                except Exception:
                    pass
                self.video_ended_event.set()
                return

    def _loop(self):
        if not self.running: return

        if self.video_ended_event.is_set():
            self._log("Video ended.")
            self._stop_detection()
            messagebox.showinfo("Finished", "Video processing complete.")
            return

        payload = None
        while not self.result_queue.empty():
            try:
                payload = self.result_queue.get_nowait()
            except queue.Empty: break

        if payload and isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "ERROR":
            _, error_message = payload
            self._log(error_message)
            self._stop_detection()
            messagebox.showerror("Worker Error", error_message)
            return

        if payload:
            frame, severity, alerts, stats, compliance_pct, fps = payload
            self.current_frame = frame
            self._display_frame(frame)

            self.violations_card.update_text(str(stats['violation_count']), ACCENT_RED if stats['violation_count'] else SAFE_COLOR)
            bar_color = SAFE_COLOR if compliance_pct > 80 else MEDIUM_COLOR if compliance_pct > 50 else ACCENT_RED
            self.compliance_card.update_text(f"{compliance_pct:.1f}%", bar_color)
            self.compliance_bar.update(compliance_pct, color=bar_color)
            self.fps_card.update_text(f"{fps:.1f} FPS", ACCENT_BLUE)
            status_text = "SECURE" if severity == "SAFE" else severity
            status_color = SAFE_COLOR if severity == "SAFE" else MEDIUM_COLOR if severity == "MEDIUM" else HIGH_COLOR if severity == "HIGH" else CRITICAL_COLOR
            self.status_banner.update(status_text, status_color)
            self.severity_badge.update(status_text, status_color)

            self.compliance_history.append(compliance_pct)
            if len(self.compliance_history) > 60:
                self.compliance_history.pop(0)
            self._draw_graph()

            if severity != "SAFE":
                self._alert(alerts)
                for alert in alerts:
                    self.log_rows.append([
                        datetime.now().isoformat(),
                        self.frame_id,
                        0,
                        alert['alert_type'],
                        f"{alert.get('confidence', 0):.3f}",
                    ])
                    
                    # Auto-save and clear log buffer to prevent memory leak
                    if len(self.log_rows) >= MAX_LOG_LINES:
                        self._log("Log buffer full. Performing auto-save...")
                        self.save_log()
                    
                    if "Violation" in alert['alert_type'] or "Fall" in alert['alert_type']:
                        zone_str = alert.get('zone_location', 'A1')
                        row_idx, col_idx = ord(zone_str[0]) - ord('A'), int(zone_str[1]) - 1
                        h_idx = row_idx * HEATMAP_COLS + col_idx
                        if 0 <= h_idx < len(self.heatmap_cells):
                            self.zone_timestamps[h_idx] = time.time()
        
        self._render_heatmap()
        self.after_id = self.root.after(10, self._loop)

    def _draw_graph(self):
        self.graph_canvas.delete("all")
        w = int(self.graph_canvas.winfo_width() or 280)
        h = int(self.graph_canvas.winfo_height() or 120)
        padding = 10
        self.graph_canvas.create_rectangle(0, 0, w, h, fill=BG_CANVAS, outline=BG_BORDER)
        if len(self.compliance_history) < 2:
            return
        points = []
        step = max(1, (w - padding * 2) / (len(self.compliance_history) - 1))
        for idx, value in enumerate(self.compliance_history):
            x = padding + idx * step
            y = h - padding - (value / 100.0) * (h - padding * 2)
            points.append((x, y))
        for i in range(len(points) - 1):
            self.graph_canvas.create_line(points[i], points[i + 1], fill=ACCENT_BLUE, width=2, smooth=True)
        for x, y in points:
            self.graph_canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=ACCENT_BLUE, outline="")

    def _render_heatmap(self):
        now = time.time()
        for zone_id, rect_id in enumerate(self.heatmap_cells):
            age = now - self.zone_timestamps.get(zone_id, 0.0)
            strength = max(0.0, min(1.0, 1.0 - age / HEATMAP_FADE_SECONDS))
            fill = self._heatmap_color(strength)
            self.heatmap_canvas.itemconfig(rect_id, fill=fill)

    def _heatmap_color(self, intensity):
        if intensity <= 0.0:
            return "#111827"
        r = int(239 * intensity + 17 * (1.0 - intensity))
        g = int(60 * (1.0 - intensity) + 18 * intensity)
        b = int(60 * (1.0 - intensity) + 24 * intensity)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _update_heatmap(self):
        self._render_heatmap()
        self.root.after(250, self._update_heatmap)

    def _update_violation_overview(self):
        if self.safety_tracker:
            summary = self.safety_tracker.movement_alerts.get_violation_summary()
            
            # Update total incidents card
            self.total_incidents_card.update_text(str(summary['total_alerts']))

            # Update recent violations text widget
            self.recent_violations_text.configure(state="normal")
            self.recent_violations_text.delete("1.0", "end")
            if summary['recent_alerts']:
                self.recent_violations_text.insert("end", "Recent Critical/High Alerts:\n", "header")
                self.recent_violations_text.tag_config("header", foreground=TEXT_MAIN, font=FONT_HEADER)
                for i, alert in enumerate(summary['recent_alerts']):
                    # Check if snapshot exists and handle potential NaN from pandas
                    snap_path = alert.get('snapshot')
                    has_snap = pd.notna(snap_path) and snap_path != ""
                    
                    tag_name = f"snap_{i}"
                    display_text = f"  • {alert.get('alert_type', 'N/A')} (W:{alert.get('worker_id', 'N/A')} @ {alert.get('zone_location', 'N/A')})"
                    
                    # Apply standard item styling
                    self.recent_violations_text.insert("end", display_text, ("alert_item", tag_name))
                    
                    if has_snap:
                        # Make it look like a link if a snapshot is available
                        self.recent_violations_text.tag_config(tag_name, foreground=ACCENT_BLUE, underline=True)
                        self.recent_violations_text.tag_bind(tag_name, "<Button-1>", lambda e, p=snap_path: self._show_snapshot_window(p))
                    
                    self.recent_violations_text.insert("end", "\n")
                    self.recent_violations_text.tag_config("alert_item", foreground=TEXT_MUTED, font=FONT_SMALL)
            else:
                self.recent_violations_text.insert("end", "No recent critical alerts.", "no_alerts")
                self.recent_violations_text.tag_config("no_alerts", foreground=TEXT_MUTED, font=FONT_SMALL)
            self.recent_violations_text.configure(state="disabled")

        # Schedule the next update
        self.after_violation_id = self.root.after(5000, self._update_violation_overview) 

    def _show_snapshot_window(self, path):
        """Opens a popup window to display the selected violation snapshot."""
        if not os.path.exists(path):
            messagebox.showwarning("File Missing", "The snapshot file no longer exists.")
            return

        win = tk.Toplevel(self.root)
        win.title("Violation Snapshot Viewer")
        win.configure(bg=BG_PANEL)
        
        try:
            img = Image.open(path)
            # Scale for viewing but maintain aspect ratio
            img.thumbnail((800, 600))
            photo = ImageTk.PhotoImage(img)
            
            lbl = tk.Label(win, image=photo, bg=BG_CANVAS, highlightthickness=1, highlightbackground=ACCENT_RED)
            lbl.image = photo # Keep reference
            lbl.pack(padx=20, pady=20)
            
            PillButton(win, text="CLOSE", command=win.destroy, bg_color=ACCENT_GREY).pack(pady=(0, 20))
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {e}")
            win.destroy()


    def _alert(self, alerts):
        now = time.time()
        if (self.sound_enabled.get() or self.voice_enabled.get()) and (now - self.last_alert_time > ALERT_INTERVAL):
            self.last_alert_time = now
            threading.Thread(target=self._play_alert, args=(alerts,), daemon=True).start()

    def _play_alert(self, alerts):
        try:
            # Determine if we have a critical situation
            is_critical = any(a.get('severity') == "CRITICAL" for a in alerts)

            if HAS_VOICE and self.voice_enabled.get() and alerts:
                engine = pyttsx3.init()
                # Use a more urgent prefix for critical alerts
                prefix = "Urgent. Emergency. " if is_critical else "Safety Alert. "
                msg = f"{prefix}{alerts[0].get('alert_type', 'Violation')} detected."
                engine.setProperty('rate', 150)
                engine.say(msg)
                engine.runAndWait()
            
            if self.sound_enabled.get():
                import winsound
                if is_critical:
                    # High-pitched siren sound (alternating frequencies)
                    for _ in range(3):
                        winsound.Beep(2500, 200)
                        winsound.Beep(1800, 200)
                else:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            print("\a", end="")

    def _display_frame(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Dynamic resizing based on current canvas geometry
        c_width = self.video_canvas.winfo_width()
        c_height = self.video_canvas.winfo_height()
        
        # Use current canvas size if mapped, else fallback to constants
        target_w = c_width if c_width > 100 else VIDEO_WIDTH
        target_h = c_height if c_height > 100 else VIDEO_HEIGHT
        
        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        image = Image.fromarray(image)
        self.current_photo = ImageTk.PhotoImage(image)
        if self.video_image_id is None:
            self.video_image_id = self.video_canvas.create_image(0, 0, anchor="nw", image=self.current_photo)
        else:
            self.video_canvas.itemconfig(self.video_image_id, image=self.current_photo)

    def _release_capture(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        finally:
            self.cap = None

    def quit_app(self):
        self._stop_detection()
        self._release_capture()
        if hasattr(self, 'after_violation_id'):
            self.root.after_cancel(self.after_violation_id)
        self.root.destroy()

    def _log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.console.configure(state="normal")
        self.console.insert("end", f"[{timestamp}] {message}\n")
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > MAX_LOG_LINES:
            self.console.delete("1.0", f"{lines - MAX_LOG_LINES + 1}.0")
        self.console.see("end")
        self.console.configure(state="disabled")

if __name__ == "__main__":
    root = tk.Tk()
    app = SafetyMonitorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.quit_app)
    root.mainloop()
