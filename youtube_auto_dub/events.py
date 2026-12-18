"""Lightweight JSONL event sink — appended by the pipeline, tailed by the dashboard."""

import json
import time
from pathlib import Path
from typing import Any, Optional

from youtube_auto_dub.settings import TEMP_DIR

# One file per run, keyed by video_id + run timestamp so concurrent runs never collide
_SINK: Optional[Path] = None
_RUN_ID: Optional[str] = None


def init(video_id: str, run_ts: int) -> Path:
    """Open (or create) the event file for this run. Call once at pipeline start."""
    global _SINK, _RUN_ID
    _RUN_ID = f"{video_id}_{run_ts}"
    run_dir = TEMP_DIR / video_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _SINK = run_dir / "events.jsonl"
    # Truncate on a fresh run so the dashboard doesn't replay stale events
    _SINK.write_text("", encoding="utf-8")
    return _SINK


def emit(
    stage: str,
    type: str,  # "start" | "progress" | "heartbeat" | "done" | "error"
    *,
    detail: str = "",
    progress_pct: Optional[float] = None,
    recoverable: bool = True,
    **extra: Any,
) -> None:
    """Append one JSON line to the current run's event file. Silent if not initialised."""
    if _SINK is None:
        return
    record: dict = {
        "run_id": _RUN_ID,
        "ts": time.time(),
        "stage": stage,
        "type": type,
        "detail": detail,
    }
    if progress_pct is not None:
        record["progress_pct"] = round(progress_pct, 1)
    if type == "error":
        record["recoverable"] = recoverable
    record.update(extra)
    with open(_SINK, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def current_sink() -> Optional[Path]:
    return _SINK


def current_run_id() -> Optional[str]:
    return _RUN_ID
