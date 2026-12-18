"""Optional lip-sync adapter: PATH CLI (musetalk/wav2lip) or isolated .venv-lipsync worker."""

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

from youtube_auto_dub.console_ui import console

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent

_LIP_SYNC_COMMANDS = (
    ("musetalk", ["--video", "{video}", "--audio", "{audio}", "--outfile", "{out}"]),
    ("wav2lip", ["--face", "{video}", "--audio", "{audio}", "--outfile", "{out}"]),
)


def _isolated_worker_paths() -> Tuple[Path, Path, Path]:
    """Return (worker_python, worker_script, wav2lip_checkpoint) for isolated .venv-lipsync."""
    venv_dir = _ROOT / ".venv-lipsync"
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    script = _ROOT / "scripts" / "lipsync_worker.py"
    ckpt = _ROOT / "vendor" / "Wav2Lip" / "checkpoints" / "wav2lip_gan.pth"
    return py, script, ckpt


def lip_sync_status() -> dict:
    """Report whether an OSS lip-sync CLI or isolated worker is ready."""
    for binary, _ in _LIP_SYNC_COMMANDS:
        exe = shutil.which(binary)
        if exe:
            return {"available": True, "engine": binary, "detail": f"PATH CLI ({exe})"}

    worker_py, worker_script, ckpt = _isolated_worker_paths()
    if worker_py.exists() and worker_script.exists() and ckpt.exists():
        return {
            "available": True,
            "engine": "wav2lip-worker",
            "detail": f"Isolated worker ({worker_py})",
        }

    return {
        "available": False,
        "engine": None,
        "detail": "Not installed (run: python scripts/setup_lipsync.py)",
    }


def try_lip_sync(video_path: Path, audio_path: Path, output_path: Path) -> Optional[Path]:
    """Run an installed lip-sync CLI or isolated worker. Returns output path, or None."""
    for binary, argv in _LIP_SYNC_COMMANDS:
        exe = shutil.which(binary)
        if not exe:
            continue
        cmd = [exe] + [
            token.format(video=str(video_path), audio=str(audio_path), out=str(output_path))
            for token in argv
        ]
        console.step(f"Lip-sync via {binary}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 1024:
            return output_path
        log.warning("%s failed: %s", binary, (res.stderr or res.stdout)[-400:])
        console.warning(f"{binary} failed — keeping original picture")
        return None

    worker_py, worker_script, ckpt = _isolated_worker_paths()
    if worker_py.exists() and worker_script.exists() and ckpt.exists():
        cmd = [
            str(worker_py),
            str(worker_script),
            "--video",
            str(video_path),
            "--audio",
            str(audio_path),
            "--out",
            str(output_path),
            "--checkpoint",
            str(ckpt),
        ]
        console.step("Lip-sync via isolated Wav2Lip worker")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 1024:
            return output_path
        log.warning("Isolated lip-sync worker failed: %s", (res.stderr or res.stdout)[-400:])
        console.warning("Isolated lip-sync worker failed — keeping original picture")
        return None

    console.warning(
        "Lip-sync skipped: neither musetalk/wav2lip on PATH nor .venv-lipsync worker found. "
        "Run `python scripts/setup_lipsync.py` to install isolated lip-sync."
    )
    return None
