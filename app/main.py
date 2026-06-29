"""Entry point for the desktop safety monitoring application."""

from __future__ import annotations

import importlib.util
import sys
import tkinter as tk
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_app() -> None:
    """Launch the existing Tkinter desktop application."""
    spec = importlib.util.spec_from_file_location("legacy_app", ROOT_DIR / "legacy_app.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load the legacy application entry point.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    root = tk.Tk()
    module.SafetyMonitorApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
