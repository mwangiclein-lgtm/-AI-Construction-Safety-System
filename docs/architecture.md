# Architecture

The system is organized into a small modular package that separates UI concerns from detection and report logic.

- app/gui: Tkinter UI entry points and window orchestration
- app/detection: detection-related modules and model loading
- app/tracking: persistence and worker tracking helpers
- app/analytics: heatmaps, trends, and compliance analysis
- app/reports: report generation and export logic
- app/utils: shared utilities

This keeps the project maintainable while preserving compatibility with the original desktop workflow.
