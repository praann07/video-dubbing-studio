"""Optional lip-sync adapter. Never fakes a mouth track if no OSS tool is installed."""

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from youtube_auto_dub.console_ui import console

log = logging.getLogger(__name__)

# Common CLIs from Wav2Lip / MuseTalk / Linly-Talker wrappers, if the intern installed one.
_LIP_SYNC_COMMANDS = (
    ("musetalk", ["--video", "{video}", "--audio", "{audio}", "--outfile", "{out}"]),
    ("wav2lip", ["--face", "{video}", "--audio", "{audio}", "--outfile", "{out}"]),
)


def lip_sync_status() -> dict:
    """Report whether an OSS lip-sync CLI or isolated worker is ready."""
    for binary, _ in _LIP_SYNC_COMMANDS:
        exe = shutil.which(binary)
        if exe:
            return {"available": True, "engine": binary, "detail": f"PATH CLI ({exe})"}
    return {
        "available": False,
        "engine": None,
        "detail": "Not installed (run: python scripts/setup_lipsync.py)",
    }


def try_lip_sync(video_path: Path, audio_path: Path, output_path: Path) -> Optional[Path]:
    """Run an installed lip-sync CLI. Returns the output path, or None to keep the original picture."""
    for binary, argv in _LIP_SYNC_COMMANDS:
        exe = shutil.which(binary)
        if not exe:
            continue
        cmd = [exe]
        for token in argv:
            cmd.append(token.format(video=str(video_path), audio=str(audio_path), out=str(output_path)))
        console.step(f"Lip-sync via {binary}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 1024:
            return output_path
        log.warning("%s failed: %s", binary, (res.stderr or res.stdout)[-400:])
        console.warning(f"{binary} failed — keeping original picture")
        return None

    console.warning(
        "Lip-sync skipped: no musetalk or wav2lip CLI on PATH. "
        "Studio mode still dubs audio; install those projects only if you have a GPU."
    )
    return None
