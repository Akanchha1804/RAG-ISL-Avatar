"""Shared temporary workspace for the MediaPipe bake scripts.

The project lives on D:, so keep multi-gigabyte video/landmark intermediates
there instead of filling the system drive. A run writes a heartbeat marker so a
later run can distinguish an abandoned workspace from one that is still active.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / ".bake-temp"
STALE_AFTER_SECONDS = 24 * 60 * 60
HEARTBEAT_SECONDS = 5 * 60


def temp_root() -> Path:
    """Return the configured bake workspace root, creating it if needed."""
    configured = os.environ.get("ISL_TEMP_DIR")
    root = Path(configured).expanduser() if configured else DEFAULT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    return root


def cleanup_stale(max_age_seconds: int = STALE_AFTER_SECONDS) -> list[Path]:
    """Remove abandoned workspaces; never touch a workspace with a fresh heartbeat."""
    root = temp_root()
    removed: list[Path] = []
    now = time.time()
    for child in root.iterdir():
        if not child.is_dir():
            continue
        marker = child / ".active"
        try:
            reference = marker if marker.exists() else child
            if now - reference.stat().st_mtime < max_age_seconds:
                continue
            shutil.rmtree(child, ignore_errors=True)
            if not child.exists():
                removed.append(child)
        except OSError:
            continue
    return removed


@contextmanager
def bake_workspace(prefix: str) -> Iterator[Path]:
    """Create a cleaned, heartbeat-tracked workspace and remove it on exit."""
    cleanup_stale()
    root = temp_root()
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
    marker = path / ".active"
    marker.write_text(
        f"pid={os.getpid()}\nstarted={time.strftime('%Y-%m-%dT%H:%M:%S')}\n",
        encoding="utf-8",
    )

    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                marker.touch()
            except OSError:
                return

    thread = threading.Thread(target=heartbeat, name="bake-temp-heartbeat", daemon=True)
    thread.start()
    try:
        yield path
    finally:
        stop.set()
        thread.join(timeout=1)
        shutil.rmtree(path, ignore_errors=True)
