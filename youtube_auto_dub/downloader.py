"""yt-dlp wrapper for downloading YouTube videos with metadata."""

import re
import shutil
import subprocess
import time
from typing import Optional

import yt_dlp

from youtube_auto_dub.console_ui import console
from youtube_auto_dub.settings import CACHE_DIR, YT_AUDIO_EXPORT_SR, YT_FORMAT, YT_MIN_FILE_SIZE, ProjectContext, VideoMetadata

_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

_YTDL_RETRIES = 3
_YTDL_BACKOFF = 2.0


def _safe_video_id(raw: str) -> str:
    """Restrict a remote-supplied video id to path-safe characters (no traversal)."""
    safe = re.sub(r"[^\w.-]", "_", str(raw or "")).lstrip(".")
    return safe[:64] or "video"


def _extract_metadata(info: dict) -> VideoMetadata:
    tags = info.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    return VideoMetadata(
        title=info.get("title", ""),
        description=info.get("description", ""),
        tags=tags,
        upload_date=info.get("upload_date"),
        duration=info.get("duration", 0.0),
        channel=info.get("channel") or info.get("uploader", ""),
        view_count=info.get("view_count", 0),
        like_count=info.get("like_count", 0),
    )


def download_project(url: str, browser: Optional[str] = None) -> ProjectContext:
    opts = {
        "format": YT_FORMAT,
        "outtmpl": str(CACHE_DIR / "%(id)s" / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
    }
    if browser:
        opts["cookiesfrombrowser"] = (browser.lower(),)

    last_error = None
    for attempt in range(_YTDL_RETRIES):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except Exception as e:
            # YouTube throttling / signature rotation failures are transient
            last_error = e
            if attempt < _YTDL_RETRIES - 1:
                console.warning(f"yt-dlp attempt {attempt + 1}/{_YTDL_RETRIES} failed: {e}; retrying")
                time.sleep(_YTDL_BACKOFF * (attempt + 1))
    else:
        raise RuntimeError(f"yt-dlp failed after {_YTDL_RETRIES} attempts: {last_error}") from last_error

    video_id = _safe_video_id(info["id"])
    vdir = CACHE_DIR / video_id
    vdir.mkdir(parents=True, exist_ok=True)
    # Container may be non-mp4 if negotiation fell back; take what landed
    videos = sorted(
        (p for p in vdir.iterdir() if p.is_file() and p.suffix.lower() not in (".wav", ".json", ".part")),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not videos:
        raise RuntimeError(f"yt-dlp produced no media file for {video_id}")
    video_path = videos[0]
    audio_path = vdir / f"{video_id}.wav"
    metadata = _extract_metadata(info)

    if not audio_path.exists() or audio_path.stat().st_size < YT_MIN_FILE_SIZE:
        console.step("Extracting audio format...")
        res = subprocess.run(
            [
                _FFMPEG,
                "-y",
                "-i",
                str(video_path.resolve()),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(YT_AUDIO_EXPORT_SR),
                "-ac",
                "1",
                str(audio_path.resolve()),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio extraction failed: {res.stderr[-500:]}")

    console.step(f"Downloaded source ({video_id})")
    return ProjectContext(
        video_id=video_id,
        video_path=video_path,
        audio_path=audio_path,
        metadata=metadata,
    )
