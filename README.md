# ⚡ YouTube Auto Dub — v3.0.0

[![CI](https://github.com/heyncth/youtube-auto-dub/actions/workflows/ci.yml/badge.svg)](https://github.com/heyncth/youtube-auto-dub/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)](Dockerfile)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

> **Translate, subtitle, and dub any YouTube video automatically.**  
> Takes a URL and a target language — handles download, transcription, translation, TTS, and final render locally.

---

## ✨ What's New in v3.0.0

- 🐳 **Docker Compose** — one-command setup with GPU support
- 🎨 **Polished Web UI** — gradient backgrounds, glassmorphism nav, real-time progress
- 🧠 **More TTS Backends** — ElevenLabs & OpenAI TTS support
- 📋 **Pre-commit Hooks** — auto-format, lint, type-check before every commit
- 🔍 **Type Checking** — mypy configuration for production-grade code
- 📊 **Progress Bars** — Rich + tqdm per-stage progress indicators
- 🔄 **Checkpoint/Resume** — crash-resume safe pipeline stages
- 📝 **Structured Logging** — JSONL logs for machine parsing
- ⚡ **Better CI** — pip caching, concurrency groups, mypy checks
- 🚀 **Version bump** — 3.0.0 with `all` extras install

---

## 🚀 Quick Start

### Docker (easiest — no setup required)

```bash
git clone https://github.com/heyncth/youtube-auto-dub.git
cd youtube-auto-dub

# CLI mode
docker compose --profile cli run --rm cli "https://youtube.com/watch?v=VIDEO_ID"

# Dashboard mode
docker compose --profile dashboard up

# GPU-accelerated
docker compose --profile gpu run --rm gpu "https://youtube.com/watch?v=VIDEO_ID"
```

### Native install

```bash
pip install "youtube-auto-dub[all]"

# For GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

---

## 📖 Usage

```bash
# Dub + subtitles (default)
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID"

# Studio quality (timing-fit + stems + speaker clones)
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" --quality studio -e qwen

# Just subtitles, Spanish
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" -m sub -l es

# Launch the interactive Studio Dashboard
youtube-auto-dub --dashboard "https://youtube.com/watch?v=VIDEO_ID"

# MCP server (for Claude Desktop / Cursor)
youtube-auto-dub-mcp
```

### Options

| Flag | Short | Description |
|------|-------|-------------|
| `url` | | YouTube URL (required) |
| `--mode` | `-m` | `sub`, `dub`, or `both` (default: `both`) |
| `--lang` | `-l` | Target language for both sub and dub |
| `--sub-lang` | `-s` | Override subtitle language |
| `--dub-lang` | `-d` | Override dubbing language |
| `--gender` | `-g` | `male` or `female` voice (default: `female`) |
| `--model` | | Whisper model: `tiny`, `base`, `small`, `medium`, `large` |
| `--quality` | | `fast` (default) or `studio` |
| `--tts-engine` | `-e` | `edge`, `qwen`, `elevenlabs`, or `openai` |
| `--llm-backend` | | `auto`, `gemini`, `xai`, `groq`, `ollama`, or `none` |
| `--bg-music` | | Mix original background audio into dub |
| `--lip-sync` | | Use musetalk/wav2lip if installed |
| `--dashboard` | | Start the live dashboard server |
| `--version` | | Show version |

---

## 🏗️ Architecture

```
YouTube URL → Download → Transcribe (Whisper) → Chunk → Translate (LLM/Google) → TTS → Mix → Render
```

Every stage is cached by input hash — reruns skip finished work.  
Checkpoints enable crash-resume at any stage.

---

## 🔧 Development

```bash
pip install -e ".[dev]"
pre-commit install
pytest tests/ -v
ruff check .
mypy youtube_auto_dub/
```

---

## 🗺️ Project Structure

```
youtube_auto_dub/          # Core package
├── pipeline.py            # Orchestrator (7-stage run)
├── command_line.py        # CLI with argparse
├── settings.py            # Centralized config + dataclasses
├── audio_processing.py    # Chunking, mixing, tempo, render
├── transcription.py       # Whisper ASR with VAD
├── translator.py          # Google Translate (RPC + scrape)
├── speech_synthesis.py    # Edge TTS + Qwen3-TTS
├── tts_backends.py        # ElevenLabs + OpenAI TTS
├── subtitles.py           # SRT parsing & refinement
├── downloader.py          # yt-dlp wrapper
├── speakers.py            # Speaker diarization
├── critic.py              # Isochrony Critic loop
├── llm_client.py          # Multi-backend LLM client
├── timing_fit.py          # Studio timing-fit
├── lip_sync.py            # Lip-sync adapter
├── vram.py                # GPU VRAM management
├── checkpoint.py          # Crash-resume checkpoints
├── progress.py            # Rich progress bars
├── logging_setup.py       # Structured JSONL logging
├── events.py              # JSONL event sink
├── report.py              # Run reports
├── mcp_server.py          # MCP stdio server
├── console_ui.py          # Rich console helpers
└── language_map.json      # Language → voice mappings
dashboard/                 # FastAPI + React dashboard
scripts/                   # Dev tools + lip-sync setup
tests/                     # 97+ pytest tests
```

---

## 🧪 Test Suite

**97 tests** covering translation, audio processing, speech synthesis, downloader, pipeline, VRAM, critic, dashboard API, MCP server, speakers, timing fit, and lip-sync.

---

## 🤝 Contributing

```bash
pip install -e ".[dev]"
pre-commit install
pytest tests/ -v
ruff check .
```

Issues and PRs welcome. Include both male and female voices when adding a language to `language_map.json`.

---

## 📄 License

MIT. See [LICENSE](LICENSE).

*Built with ❤️ by Nguyen Cong Thuan Huy ([@mangodxd](https://github.com/mangodxd)) and the community*
