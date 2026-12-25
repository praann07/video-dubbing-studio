"""Structured logging setup — JSONL file + Rich console + optional file handler."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class StructuredFormatter(logging.Formatter):
    """JSONL formatter for machine-readable logs."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            entry.update(record.extra_fields)
        if record.exc_info and record.exc_info[0]:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


_LOG_SINK: Path | None = None


def setup_logging(
    *,
    level: int = logging.INFO,
    log_dir: Path | None = None,
    log_file: str | None = None,
) -> None:
    """Configure root logger with structured JSONL output + stderr handler.

    Args:
        level: Logging level (default: INFO).
        log_dir: Directory for the JSONL log file (default: None = no file).
        log_file: Name of the log file (default: ``pipeline.log``).
    """
    global _LOG_SINK

    root = logging.getLogger()
    root.setLevel(level)

    # Remove existing handlers to avoid duplicates on re-init
    for h in list(root.handlers):
        root.removeHandler(h)

    # Stderr handler (human-readable)
    stderr = logging.StreamHandler(sys.stderr)
    stderr.setLevel(level)
    stderr.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    )
    root.addHandler(stderr)

    # JSONL file handler
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fname = log_file or "pipeline.log"
        sink = log_dir / fname
        fh = logging.FileHandler(str(sink), encoding="utf-8", mode="a")
        fh.setLevel(level)
        fh.setFormatter(StructuredFormatter())
        root.addHandler(fh)
        _LOG_SINK = sink


def get_log_sink() -> Path | None:
    """Return the current JSONL log file path, or None if not configured."""
    return _LOG_SINK


def log_with_fields(logger: logging.Logger, level: int, msg: str, **fields) -> None:
    """Emit a log record with extra structured fields."""
    record = logger.makeRecord(logger.name, level, "", 0, msg, (), None)
    record.extra_fields = fields  # type: ignore[attr-defined]
    logger.handle(record)
