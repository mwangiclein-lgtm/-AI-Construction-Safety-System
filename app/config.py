"""Application-level configuration helpers for the package layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from config import ALERT_INTERVAL, CLASS_NAMES, FRAME_SKIP, IMGSZ, RESTRICTED_ZONE, VIOLATION_CLASS_IDS

ROOT_DIR: Final[Path] = Path(__file__).resolve().parents[1]
LOG_DIR: Final[Path] = ROOT_DIR / "logs"
REPORT_DIR: Final[Path] = ROOT_DIR / "reports"
SCREENSHOT_DIR: Final[Path] = ROOT_DIR / "screenshots"
WEIGHTS_DIR: Final[Path] = ROOT_DIR / "weights"


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration values used by the application package."""

    root_dir: Path = ROOT_DIR
    log_dir: Path = LOG_DIR
    report_dir: Path = REPORT_DIR
    screenshot_dir: Path = SCREENSHOT_DIR
    weights_dir: Path = WEIGHTS_DIR
    frame_skip: int = FRAME_SKIP
    img_size: int = IMGSZ
    alert_interval: float = ALERT_INTERVAL
    restricted_zone: tuple[float, float, float, float] = RESTRICTED_ZONE
    class_names: dict[int, str] = field(default_factory=lambda: dict(CLASS_NAMES))
    violation_class_ids: set[int] = field(default_factory=lambda: set(VIOLATION_CLASS_IDS))


DEFAULT_CONFIG: Final[AppConfig] = AppConfig()
