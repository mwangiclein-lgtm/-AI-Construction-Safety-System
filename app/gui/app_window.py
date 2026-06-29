"""Tkinter window wrapper for the legacy desktop application."""

from __future__ import annotations

import importlib.util
import sys
import tkinter as tk
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def create_and_run_app() -> None:
    """Load and run the existing Tkinter app."""
    spec = importlib.util.spec_from_file_location("legacy_app", ROOT_DIR / "legacy_app.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load the legacy Tkinter app module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    root = tk.Tk()
    module.SafetyMonitorApp(root)
    root.mainloop()
