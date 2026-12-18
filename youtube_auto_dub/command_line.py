#!/usr/bin/env python3
"""CLI — global-standard flags, launch pipeline."""

import argparse
import asyncio
import shutil
import threading
import time

from youtube_auto_dub import __version__
from youtube_auto_dub.console_ui import console
from youtube_auto_dub.pipeline import run
from youtube_auto_dub.settings import DEFAULT_GENDER, DEFAULT_TTS_ENGINE, LLM_DEFAULT_BACKEND, TEMP_DIR


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="youtube-auto-dub",
        description="Translate, subtitle, and dub any YouTube video automatically",
    )

    # ── Positional ────────────────────────────────────────────────────
    p.add_argument("url", help="YouTube video URL")

    # ── Language ──────────────────────────────────────────────────────
    lang = p.add_argument_group("Language")
    lang.add_argument("-l", "--lang", default="en", help="Target language code (default: en)")
    lang.add_argument("-s", "--sub-lang", dest="lang_sub", help="Subtitle language (overrides --lang)")
    lang.add_argument("-d", "--dub-lang", dest="lang_dub", help="Dubbing language (overrides --lang)")
    lang.add_argument("--source-lang", dest="lang_src", help="Source language code (skips Whisper auto-detection)")

    # ── Mode ──────────────────────────────────────────────────────────
    mode = p.add_argument_group("Mode")
    mode.add_argument("-m", "--mode", choices=["sub", "dub", "both"], default="both", help="Processing mode (default: both)")
    mode.add_argument(
        "-g", "--gender", choices=["male", "female"], default=DEFAULT_GENDER, help=f"Voice gender (default: {DEFAULT_GENDER})"
    )

    # ── Model ─────────────────────────────────────────────────────────
    mdl = p.add_argument_group("Model")
    mdl.add_argument(
        "--model",
        "--whisper",
        dest="whisper_model",
        help="Whisper model size: tiny, base, small, medium, large (default: base; studio uses small/medium)",
    )
    mdl.add_argument(
        "--quality",
        choices=["fast", "studio"],
        default="fast",
        help="fast = current defaults. studio = timing-fit + background stems + speaker clones",
    )
    mdl.add_argument("-b", "--browser", help="Browser for cookie auth: chrome, edge, firefox")

    # ── Engine ────────────────────────────────────────────────────────
    eng = p.add_argument_group("Engine")
    eng.add_argument(
        "-e", "--tts-engine", choices=["edge", "qwen"], default=DEFAULT_TTS_ENGINE, help=f"TTS engine (default: {DEFAULT_TTS_ENGINE})"
    )
    eng.add_argument("--voice", dest="voice_theme", help="Voice persona for Qwen3-TTS: narrator-m, young-f, etc.")
    eng.add_argument("--voice-clone", action="store_true", dest="auto_clone", help="Auto-clone voice from source audio (Qwen3-TTS only)")
    eng.add_argument(
        "--llm-backend",
        choices=["auto", "gemini", "xai", "groq", "ollama", "none"],
        default=LLM_DEFAULT_BACKEND,
        help="LLM backend for context translation + critic loop (default: auto)",
    )

    # ── Processing ────────────────────────────────────────────────────
    proc = p.add_argument_group("Processing")
    proc.add_argument("--no-tempo", action="store_true", help="Disable tempo alignment (paste at original speed)")
    proc.add_argument("--no-vad", action="store_true", help="Disable voice-activity detection")
    proc.add_argument("--no-diarize", action="store_true", help="Disable speaker diarization (all segments → one voice)")
    proc.add_argument("--speakers", dest="n_speakers", type=int, default=None, help="Force exact speaker count for diarization")
    proc.add_argument("--bg-music", action="store_true", dest="preserve_bg", help="Mix original background audio into dub")
    proc.add_argument(
        "--lip-sync",
        action="store_true",
        help="Run musetalk or wav2lip if installed; otherwise keep the original picture",
    )
    proc.add_argument("-o", "--output-dir", help="Output directory (default: ./output)")

    # ── Dashboard ─────────────────────────────────────────────────────
    dash = p.add_argument_group("Dashboard")
    dash.add_argument("--dashboard", action="store_true", help="Start the live dashboard server and open browser")
    dash.add_argument("--demo", metavar="URL", help="Run a short video and open the Live Run screen")

    # ── Info ──────────────────────────────────────────────────────────
    p.add_argument("--version", action="version", version=f"youtube-auto-dub v{__version__}")

    return p


# Only pipeline-owned files: YAD_TEMP_DIR may point at a user directory
_TEMP_PATTERNS = (
    "tts_*.wav",
    "*_sped.wav",
    "*_slow.wav",
    "dub_*.wav",
    "subtitles.srt",
    "ref.srt",
    "ambient.wav",
    "*.loud.wav",
    "*.amb.wav",
)


def _clean_temp() -> None:
    if not TEMP_DIR.exists():
        return
    for pattern in _TEMP_PATTERNS:
        for path in TEMP_DIR.rglob(pattern):
            if path.is_file():
                path.unlink(missing_ok=True)


def _check_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        console.print(f"\n[red]Error: required tool(s) not found in PATH: {', '.join(missing)}[/red]")
        raise SystemExit(1)


def main():
    p = _parser()
    args = p.parse_args()

    # Dashboard-only mode: start server and open browser, no pipeline run
    if getattr(args, "dashboard", False):
        from dashboard.server import start_server
        start_server(open_browser=True)
        return

    # Demo mode: start the dashboard first so the Live Run screen can tail
    # events while the pipeline runs, then run the pipeline for the given URL.
    if getattr(args, "demo", None):
        args.url = args.demo
        try:
            from dashboard.server import start_server

            threading.Thread(target=start_server, kwargs={"open_browser": True}, daemon=True).start()
        except ImportError:
            console.warning("Dashboard not available — run: pip install '.[dashboard]'")

    _check_ffmpeg()

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        raise SystemExit(1)
    else:
        _clean_temp()

    # Keep the process alive in demo mode so the dashboard stays up after the run
    if getattr(args, "demo", None):
        try:
            console.print("[#6b7280]Dashboard running — press Ctrl+C to stop.[/#6b7280]")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
