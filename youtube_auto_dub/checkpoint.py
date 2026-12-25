"""Checkpoint / resume system — crash-resume safe pipeline stages.

Each stage writes a small JSON marker when it finishes. On restart, the
pipeline skips completed stages and picks up where it left off.
"""

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CHECKPOINT_FILE = "checkpoint.json"


def save(checkpoint_dir: Path, stage: str, data: dict | None = None) -> None:
    """Record that *stage* completed successfully."""
    path = checkpoint_dir / CHECKPOINT_FILE
    existing: dict[str, Any] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing[stage] = data or {}
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    log.debug("Checkpoint saved: %s", stage)


def load(checkpoint_dir: Path) -> dict[str, Any]:
    """Return the checkpoint dict — keys are completed stage names."""
    path = checkpoint_dir / CHECKPOINT_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def has_completed(checkpoint_dir: Path, stage: str) -> bool:
    """Return True if *stage* was already checkpointed."""
    return stage in load(checkpoint_dir)


def clear(checkpoint_dir: Path) -> None:
    """Remove the checkpoint file (e.g. after a successful full run)."""
    path = checkpoint_dir / CHECKPOINT_FILE
    if path.exists():
        path.unlink()
        log.debug("Checkpoint cleared")
