from pathlib import Path

from app.config import DEFAULT_CONFIG


def test_project_root_is_resolved() -> None:
    assert Path(DEFAULT_CONFIG.root_dir).exists()


def test_default_config_values() -> None:
    assert DEFAULT_CONFIG.frame_skip >= 1
    assert DEFAULT_CONFIG.img_size > 0
    assert DEFAULT_CONFIG.alert_interval > 0
