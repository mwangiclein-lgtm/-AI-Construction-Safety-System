"""
ui_components.py — reusable pure Tkinter widgets for the safety monitor.
"""

import tkinter as tk
from tkinter import ttk
from theme import BG_CARD, BG_BORDER, BG_CANVAS, TEXT_MAIN, TEXT_MUTED, ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_YELLOW, ACCENT_RED, ACCENT_GREY, FONT_HEADER, FONT_BODY, FONT_SMALL

class StatCard(tk.Frame):
    def __init__(self, master, title, value, accent, width=260, **kwargs):
        super().__init__(master, bg=BG_CARD, bd=0, highlightthickness=1, highlightbackground=BG_BORDER, **kwargs)
        self.title_label = tk.Label(self, text=title, bg=BG_CARD, fg=TEXT_MUTED, font=FONT_SMALL)
        self.title_label.pack(anchor="w", padx=10, pady=(10, 0))
        self.value_label = tk.Label(self, text=value, bg=BG_CARD, fg=accent, font=FONT_HEADER)
        self.value_label.pack(anchor="w", padx=10, pady=(2, 10))
        self.configure(width=width)

    def update_text(self, value, accent=None):
        self.value_label.config(text=value)
        if accent:
            self.value_label.config(fg=accent)

class AlertBanner(tk.Frame):
    def __init__(self, master, text="SYSTEM IDLE", bg_color=ACCENT_GREY, **kwargs):
        super().__init__(master, bg=bg_color, bd=0, **kwargs)
        self.label = tk.Label(self, text=text, bg=bg_color, fg=TEXT_MAIN, font=FONT_HEADER)
        self.label.pack(fill="both", padx=12, pady=8)

    def update(self, text, bg_color):
        self.config(bg=bg_color)
        self.label.config(text=text, bg=bg_color)

class PillButton(tk.Button):
    def __init__(self, master, text, command=None, bg_color=ACCENT_BLUE, fg_color=TEXT_MAIN, **kwargs):
        kwargs.setdefault('font', FONT_BODY)
        super().__init__(master, text=text, command=command, bg=bg_color, fg=fg_color,
                         activebackground=bg_color, activeforeground=fg_color,
                         relief="flat", bd=0, cursor="hand2", **kwargs)
        self.default_bg = bg_color

class SeverityBadge(tk.Canvas):
    def __init__(self, master, text="IDLE", color=ACCENT_GREY, width=140, height=36, **kwargs):
        super().__init__(master, width=width, height=height, bg=BG_CARD, highlightthickness=0, **kwargs)
        self.text = text
        self.color = color
        self.oval = self.create_oval(8, 8, 28, 28, fill=self.color, outline="")
        self.label = self.create_text(50, 18, anchor="w", text=self.text, fill=TEXT_MAIN, font=FONT_BODY)
        self.update(text, color)

    def update(self, text, color):
        self.color = color
        self.text = text
        self.itemconfig(self.oval, fill=self.color)
        self.itemconfig(self.label, text=self.text)

class ComplianceBar(tk.Canvas):
    def __init__(self, master, percentage=100.0, width=240, height=18, **kwargs):
        super().__init__(master, width=width, height=height, bg=BG_CANVAS, highlightthickness=0, **kwargs)
        self.width = width
        self.height = height
        self.rect = self.create_rectangle(0, 0, width, height, fill=ACCENT_GREEN, outline="")
        self.text = self.create_text(width - 10, height // 2, anchor="e", text=f"{percentage:.0f}%", fill=TEXT_MAIN, font=FONT_SMALL)
        self.update(percentage)

    def update(self, percentage, color=None):
        fill_width = int(max(0, min(100, percentage)) / 100 * self.width)
        self.coords(self.rect, 0, 0, fill_width, self.height)
        if color:
            self.itemconfig(self.rect, fill=color)
        self.itemconfig(self.text, text=f"{percentage:.0f}%")

class LoadingOverlay(tk.Toplevel):
    def __init__(self, master, message="Initializing AI Models..."):
        super().__init__(master)
        self.title("Please Wait")
        self.geometry("400x180")
        self.configure(bg=BG_CARD)
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()

        # Center the window relative to parent
        self.update_idletasks()
        master_x = master.winfo_rootx()
        master_y = master.winfo_rooty()
        master_w = master.winfo_width()
        master_h = master.winfo_height()
        x = master_x + (master_w // 2) - 200
        y = master_y + (master_h // 2) - 90
        self.geometry(f"+{x}+{y}")

        tk.Label(self, text="AI SYSTEM INITIALIZATION", bg=BG_CARD, fg=ACCENT_BLUE, font=FONT_HEADER).pack(pady=(25, 5))
        tk.Label(self, text=message, bg=BG_CARD, fg=TEXT_MAIN, font=FONT_SMALL).pack(pady=(0, 15))
        
        self.progress = ttk.Progressbar(self, orient="horizontal", length=300, mode="indeterminate")
        self.progress.pack(pady=10)
        self.progress.start(10)

    def close(self):
        self.progress.stop()
        self.destroy()
