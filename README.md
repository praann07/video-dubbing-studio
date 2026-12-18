# youtube-auto-dub

[![CI](https://github.com/heyncth/youtube-auto-dub/actions/workflows/ci.yml/badge.svg)](https://github.com/heyncth/youtube-auto-dub/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Translate, subtitle, and dub any YouTube video automatically. Takes a URL and a target language — handles download, transcription, translation, TTS, and final render locally.

`--quality studio` is the internship-grade path: tighter ASR, timing-fit translations, Demucs (or HPSS) background stems, and per-speaker clones when Qwen TTS is installed. It is **not** HeyGen. Lip-sync is opt-in and only runs if you install `musetalk` or `wav2lip` yourself.

---

## How it works

```
YouTube URL → Download → Transcribe (Whisper) → Chunk → Translate (Google) → TTS → Mix → Render
```

1. **Download** — video + audio via `yt-dlp`
2. **Transcribe** — Whisper ASR with VAD and temperature fallback
3. **Chunk** — groups into natural speech segments (≤10s, ≤84 chars, split at silences)
4. **Translate** — Google Translate (RPC → scrape fallback), 25 segments per request
5. **TTS** — Edge TTS or Qwen3-TTS with voice cloning & personas
6. **Mix** — tempo-aligned TTS overlaid with optional background music
7. **Render** — burns subtitles and/or replaces audio via FFmpeg

---

## Getting started

### Prerequisites

- Python 3.10+
- FFmpeg in PATH
- (Optional) CUDA GPU for faster Whisper

```bash
# macOS
brew install ffmpeg
# Ubuntu/Debian
sudo apt install ffmpeg
# Windows — https://ffmpeg.org/download.html
```

### Install

```bash
git clone https://github.com/heyncth/youtube-auto-dub.git
cd youtube-auto-dub
pip install .
pip install ".[ambient]"  # optional: background-music mixing (librosa)
pip install ".[studio]"   # Demucs stems + librosa + resemblyzer (large download)
```

For GPU:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Usage

```bash
# Dub + subtitles in Vietnamese (default)
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID"

# Or via python -m
python -m youtube_auto_dub "https://youtube.com/watch?v=VIDEO_ID"

# Just subtitles, Spanish
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" -m sub -l es

# Studio quality (timing-fit + stems + speaker clones when using Qwen)
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" --quality studio -e qwen

# Dubbing only, French, female voice
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" -m dub -l fr -g female

# Different languages for subs and dub
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" -m both -s en -d vi

# Age-restricted — pull cookies from browser
youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID" -b chrome

# Launch the interactive Studio Dashboard (paste URL, edit segments, A/B compare)
youtube-auto-dub --dashboard "https://youtube.com/watch?v=VIDEO_ID"

# Setup isolated Lip-Sync worker (add --cu128 --upgrade-main-torch for RTX 50-series)
python scripts/setup_lipsync.py --cu128

# Start MCP stdio server (for Claude Desktop / Cursor / Antigravity)
youtube-auto-dub-mcp
```

### All options

| Flag | Short | Description |
|------|-------|-------------|
| `url` | | YouTube URL (required) |
| `--mode` | `-m` | `sub`, `dub`, or `both` (default: `both`) |
| `--lang` | `-l` | Target language for both sub and dub |
| `--sub-lang` | `-s` | Override subtitle language |
| `--dub-lang` | `-d` | Override dubbing language |
| `--gender` | `-g` | `male` or `female` voice (default: `female`) |
| `--model` | | Whisper model: `tiny`, `base`, `small`, `medium`, `large` (default: `base`) |
| `--browser` | `-b` | Cookie source: `chrome`, `edge`, `firefox` |
| `--tts-engine` | `-e` | `edge` or `qwen` (default: `edge`) |
| `--llm-backend` | | `auto`, `gemini`, `groq`, `ollama`, or `none` (default: `auto`) |
| `--voice` | | Qwen3-TTS persona: `narrator-m`, `young-f`, etc. |
| `--voice-clone` | | Auto-clone voice from source audio |
| `--source-lang` | | Source language code (default: auto-detect) |
| `--no-tempo` | | Disable tempo alignment |
| `--no-vad` | | Disable voice-activity detection |
| `--quality` | | `fast` (default) or `studio` |
| `--bg-music` | | Mix original background audio into dub |
| `--lip-sync` | | Use musetalk/wav2lip if installed |
| `--output-dir` | `-o` | Output directory (default: `./output`) |
| `--version` | | Show version |

---

## Configuration

All defaults are centralized in `youtube_auto_dub/settings.py` and can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `YAD_CACHE_DIR` | `./.cache` | Download cache + pipeline caches |
| `YAD_TEMP_DIR` | `./temp` | Intermediates (swept after a successful run) |
| `YAD_OUTPUT_DIR` | `./output` | Final videos |
| `YAD_SAMPLE_RATE` | `24000` | TTS sample rate |
| `YAD_EXPORT_SR` | `16000` | Source audio export rate (Whisper-native) |
| `YAD_AMBIENT_GAIN` | `0.15` | Background music volume during speech (swells in pauses) |
| `GEMINI_API_KEY` / `GROQ_API_KEY` | *(unset)* | Optional free-tier LLM keys for context translation + Isochrony Critic |
| `YAD_OLLAMA_URL` / `YAD_OLLAMA_MODEL` | `http://127.0.0.1:11434` | Local Ollama endpoint for offline LLM translation + critic loop |

Voices are mapped in `youtube_auto_dub/language_map.json`. Edit to add languages or change voices:

```json
{
  "es": {
    "name": "Spanish",
    "voices": {
      "female": ["es-ES-ElviraNeural"],
      "male": ["es-ES-JorgeNeural"]
    }
  }
}
```

Common codes: `es` `fr` `de` `it` `pt` `ja` `ko` `zh` `ar` `hi` `ru` `vi` `th`

---

## Caching and reruns

Everything lives in `YAD_CACHE_DIR/<video_id>/`:

| File | Contents |
|------|----------|
| `<video_id>.mp4`, `<video_id>.wav` | Source media (re-download skipped when present) |
| `segments_<model>.json` | Transcription, keyed by Whisper model |
| `trans_<model>_<src>_<tgt>.json` | Translation, keyed by model and language pair |
| `tts/<key>.wav` | Synthesized speech per segment, keyed by engine+voice+text (crash-resume safe) |

A rerun with the same flags skips download, transcription, and translation — it goes straight to TTS and render. Change the Whisper model or target language and only that step re-runs. Delete the video's folder to force a full run.

Intermediates that are re-created each run (`dub_*.wav`, `subtitles.srt`, ...) live in `YAD_TEMP_DIR` and are swept **only after a successful run** — if processing crashes you keep the intermediates for debugging. TTS clips are cached under the video's cache folder, so reruns and resumed runs skip synthesis.

Final videos land in `output/Output_<mode>_<langs>_<video_id>.mp4`.

---

## Errors

- Any failure exits with code `1`, so scripts and cron jobs can detect it.
- Translation failures abort with the underlying RPC/scrape error. The tool never renders a video with untranslated text labeled as success.

---

## Project structure

```
youtube_auto_dub/
├── __init__.py            # Package version
├── __main__.py            # python -m support
├── command_line.py        # argparse with global-standard flags
├── pipeline.py            # Pipeline orchestrator (7-step run)
├── settings.py            # Dataclasses + all centralized constants
├── audio_processing.py    # Chunking, mixing, tempo align, loudness, render
├── transcription.py       # Whisper ASR with VAD & metadata prompt
├── subtitles.py           # SRT parsing, resplit, refinement
├── speech_synthesis.py    # Edge TTS + Qwen3-TTS synthesis
├── translator.py          # Google Translate (RPC + scrape)
├── downloader.py          # yt-dlp wrapper with metadata
├── console_ui.py          # Rich console helpers
└── language_map.json      # Language → voice mappings
tests/
├── test_settings.py       # Dataclass tests
├── test_translator.py     # Translation logic tests (no network)
├── test_audio_processing.py  # Grouping, loudnorm, tempo budget tests
└── test_speech_synthesis.py  # Voice lookup + cache key tests
.github/workflows/
└── ci.yml            # Ruff lint + pytest
scripts/
└── generate_lang_map.py  # Dev tool: rebuilds language_map.json from Edge voice list
```

---

## Known issues

**FFmpeg not found** — add FFmpeg to PATH.

**CUDA OOM** — use `--model tiny` or `--model base`.

**YouTube auth errors** — close browser fully before `--browser chrome`.

---

## Contributing

```bash
pip install -e ".[dev]"
pytest tests/ -v
ruff check .
```

Issues and PRs welcome. Include both male and female voices when adding a language to `language_map.json`.

---

## License

MIT. See [LICENSE](LICENSE).

*Built by Nguyen Cong Thuan Huy ([@mangodxd](https://github.com/mangodxd))*
