"""Lightweight JSONL event sink — appended by the pipeline, tailed by the dashboard."""

import json
import time
from pathlib import Path
from typing import Any

from youtube_auto_dub.settings import TEMP_DIR

# Permanent, per-run tracking files (survive temp cleanup): logs/<video>_<ts>/run.json + run.log
LOG_ROOT = TEMP_DIR.parent / "logs"
STAGE_ORDER = ["download", "stems", "transcribe", "diarize", "translate", "synthesize", "critic", "assemble", "subtitles", "render"]
_STATE: dict | None = None
_RUN_DIR: Path | None = None

# One file per run, keyed by video_id + run timestamp so concurrent runs never collide
_SINK: Path | None = None
_RUN_ID: str | None = None


def _flush() -> None:
    """Rewrite run.json (+ latest.json) from the in-memory state. Never raises."""
    if _STATE is None or _RUN_DIR is None:
        return
    try:
        _STATE["updated"] = time.time()
        blob = json.dumps(_STATE, ensure_ascii=False, indent=1)
        for target in (_RUN_DIR / "run.json", LOG_ROOT / "latest.json"):
            tmp = target.with_suffix(".tmp")
            tmp.write_text(blob, encoding="utf-8")
            tmp.replace(target)
    except OSError:
        pass


def set_meta(**meta: Any) -> None:
    """Attach run facts (target language, video duration, title...) to the tracking log."""
    if _STATE is not None:
        _STATE["meta"].update({k: v for k, v in meta.items() if v not in (None, "")})
        _flush()


def _track(record: dict) -> None:
    if _STATE is None or _RUN_DIR is None:
        return
    stage, kind, ts = record["stage"], record["type"], record["ts"]
    st = _STATE["stages"].setdefault(stage, {"status": "pending", "start": None, "end": None, "detail": "", "progress": None})
    if kind == "start":
        st.update(status="running", start=ts, end=None, detail=record.get("detail", ""))
    elif kind == "done":
        st.update(status="done", end=ts, detail=record.get("detail", ""), progress=100)
        if st["start"] is None:
            st["start"] = ts
    elif kind == "error":
        if not record.get("recoverable", True):
            st.update(status="error", end=ts)
        st["detail"] = record.get("detail", "")
    elif "progress_pct" in record:
        st["progress"] = record["progress_pct"]
    if kind in ("start", "done", "error"):
        _STATE["timeline"].append({"t": round(ts - _STATE["started"], 2), "stage": stage, "type": kind, "detail": record.get("detail", "")})
        try:
            with open(_RUN_DIR / "run.log", "a", encoding="utf-8") as f:
                f.write(f"[+{ts - _STATE['started']:8.1f}s] {stage:<11} {kind:<6} {record.get('detail', '')}\n")
        except OSError:
            pass
    if kind == "done" and stage == "render":
        _STATE["finished"] = ts
        if record.get("output"):
            _STATE["meta"]["output"] = record["output"]
    _flush()


def init(video_id: str, run_ts: int, **meta: Any) -> Path:
    """Open (or create) the event file for this run. Call once at pipeline start."""
    global _SINK, _RUN_ID, _STATE, _RUN_DIR
    _RUN_ID = f"{video_id}_{run_ts}"
    run_dir = TEMP_DIR / video_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _SINK = run_dir / "events.jsonl"
    # Truncate on a fresh run so the dashboard doesn't replay stale events
    _SINK.write_text("", encoding="utf-8")
    _RUN_DIR = LOG_ROOT / _RUN_ID
    _RUN_DIR.mkdir(parents=True, exist_ok=True)
    _STATE = {
        "run_id": _RUN_ID,
        "video_id": video_id,
        "started": float(meta.pop("started", run_ts)),
        "finished": None,
        "meta": dict(meta),
        "order": STAGE_ORDER,
        "stages": {n: {"status": "pending", "start": None, "end": None, "detail": "", "progress": None} for n in STAGE_ORDER},
        "timeline": [],
    }
    (_RUN_DIR / "run.log").write_text(f"RUN {_RUN_ID}\n", encoding="utf-8")
    _flush()
    return _SINK


def emit(
    stage: str,
    type: str,  # "start" | "progress" | "heartbeat" | "done" | "error"
    *,
    detail: str = "",
    progress_pct: float | None = None,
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
    _track(record)
    with open(_SINK, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def current_sink() -> Path | None:
    return _SINK


def current_run_id() -> str | None:
    return _RUN_ID
