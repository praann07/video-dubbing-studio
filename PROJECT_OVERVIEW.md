# PROJECT OVERVIEW — youtube-auto-dub (living document)

> **How this file works:** this is the single, always-current description of the
> project. Every time a change lands in the repo, the relevant sections below are
> updated and a line is appended to the Change Log at the bottom. If this file
> and the code disagree, the code is right and this file is a bug.

- **Last updated:** 2026-12-18
- **Latest commit:** `293f87c`..HEAD — `feat/mesmerizer-v3` branch: **Milestones 1, 2 & 3 complete** (M1 Agentic Core + Isochrony Critic, M2 Interactive Studio UI + MCP Server, M3 Isolated Lip-Sync Worker & Blackwell `cu128` setup)
- **Tests:** 96 passing · **Lint:** ruff clean · **Frontend:** Vite production build verified
- **Verified end-to-end:** yes (19 s YouTube video, English + German dubs, warm reruns ~3 s)

### Roadmap (v4 Agentic Dubbing Studio)
1. **Milestone 1 (Complete):** GPU VRAM guard (`sm_120` check + `gpu_stage`), pre-ASR Demucs stem split, sidechain-ducked ambient mixing, $F_0$ gender-aware diarization, multi-backend LLM client (Gemini / Groq / local Ollama), and closed-loop **Isochrony Critic** (replace destructive tail-chopping with duration-targeted paraphrasing).
2. **Milestone 2 (Complete):** Interactive full-stack Studio dashboard (`POST /api/runs` job launcher, `GET /api/system`, live critic feed, inline segment editor + single-clip re-synth `PATCH /api/runs/{id}/segments/{idx}`, A/B compare) + zero-dependency stdio MCP server (`youtube-auto-dub-mcp`).
3. **Milestone 3 (Complete):** Isolated `.venv-lipsync` worker (`scripts/lipsync_worker.py`) + one-command installer (`scripts/setup_lipsync.py --cu128 --upgrade-main-torch`) for Wav2Lip / RTX 50-series (`sm_120`).

---

## 1) WHAT PROBLEM DOES THIS SOLVE

YouTube videos exist in one language. The rest of the world can't understand them,
and professional dubbing costs thousands of dollars and takes weeks per video.

**This project turns a YouTube URL (any source language) into a dubbed video in a
target language (English by default), with subtitles** — keeping the original
picture, the original timing, and a natural-sounding synthesized voice. It runs
locally using free, proven engines: yt-dlp (download), faster-whisper (speech to
text), Google Translate (meaning transfer), edge-tts / Qwen3-TTS (speech
synthesis), FFmpeg (mixing and muxing).

Primary use case: the internship assignment — "same video, same energy, just with
natural English audio" — plus any long-form YouTube content (10–60 min) on
consumer hardware.

---

## 2) HOW DOES IT SOLVE THIS PROBLEM

The problem is decomposed into seven sub-problems, each handled by the cheapest
tool that already solves it well (no re-implementation):

| Sub-problem | Solution | Where |
|---|---|---|
| Get the video | yt-dlp download (3 retries, backoff), video-id sanitized for paths, audio extracted to 16 kHz mono WAV | `downloader.py` |
| Speech → text with timestamps | faster-whisper: VAD speech clips → batched GPU inference → word timestamps; metadata prompt conditions the model; confidence gates (`no_speech_prob`, `avg_logprob`) drop music/hallucinations; text scrubbed | `transcription.py` |
| Subtitle-sized chunks | long Whisper segments split at word gaps (`refine_segments`), then merged into ≤10 s / ≤84-char segments | `subtitles.py` + `audio_processing.py` |
| Translate the meaning | Google Translate (unofficial RPC first, HTML scrape fallback), 25-segment batches with per-segment fallback, bounded retry/backoff, typed errors; skips when source == target; `--source-lang` override | `translator.py` + `pipeline.py` |
| Speak naturally | **edge-tts** neural voices by language+gender (default), or Qwen3-TTS with voice cloning/personas (optional). Edge MP3 output transcoded to genuine PCM WAV; every clip cached under a SHA-256 key; bounded concurrency; per-segment failure isolation | `speech_synthesis.py` |
| Fit into original timing + mix | each TTS clip placed at its source slot, gently time-stretched with FFmpeg `atempo` only when needed (≤1.35× speed-up / ≥0.88× slowdown), cosine crossfades, silence-aware trim on the last clip; two-pass loudnorm to the original loudness; optional background preservation (Demucs `no_vocals` when installed, else HPSS). `--quality studio` also shortens overlong dub lines to a per-language character budget before TTS. `--no-tempo` places clips on a silent timeline (replaces the source audio) | `audio_processing.py` + `timing_fit.py` |
| Render the final video | FFmpeg mux: new audio track + **video stream-copied** (no visual re-encode) when no subtitles are burned in; burns the SRT via `subtitles=` when enabled; FFmpeg errors surfaced with stderr | `audio_processing.py` |

Cross-cutting design:

- **One orchestrator, thin helpers.** Only `pipeline.py` knows the stage order; every
  other module is a library of small functions.
- **Every expensive result is cached** (download, transcription, translation, TTS),
  keyed by its inputs, so reruns and crash-resumes skip finished work.
- **All configuration in one file** (`settings.py` constants + env vars).
- **Fail loudly, never silently**: translation failure aborts (no untranslated output
  labeled success), render errors include FFmpeg stderr, `--output-dir` outside the
  output root is a hard error, missing FFmpeg/FFprobe is a startup error.
- **Defense at trust boundaries**: remote video ids sanitized, file writes confined to
  pipeline-owned directories (`_confine`), subprocess calls use argument lists (no shell).
- **Observable**: per-stage timing table printed at the end (Download / Transcribe /
  Translate / Synthesize / Assemble / Subtitles / Render / TOTAL).

Accepted trade-offs:
- Translation uses unofficial Google endpoints (free, no key; brittle by nature — has
  retry + scrape fallback + per-segment retry).
- TTS is free-neural, not voice-cloned by default (cloning is opt-in, GPU-heavy).
- Tempo adjustment is capped to avoid chipmunk/slow-motion artifacts.
- Background-music preservation prefers Demucs (`pip install '.[studio]'`) and falls back to HPSS.

---

## 3) WORKFLOW OF THE ENTIRE REPO

```text
$ youtube-auto-dub "https://youtube.com/watch?v=VIDEO_ID"             # console script
$ python -m youtube_auto_dub "https://youtube.com/watch?v=VIDEO_ID"   # module

defaults: target language = en, mode = both (subs + dub), engine = edge, ASR = base
```

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 1 DOWNLOAD    yt-dlp → .cache/<id>/<id>.mp4 (retry ×3)                     │
│               ffmpeg → .cache/<id>/<id>.wav (16 kHz mono)                  │
│ 2 TRANSCRIBE  faster-whisper (VAD → batched → word timestamps + gates)     │
│               → refine_segments (split) → group_segments (≤10s/84 chars)   │
│               cache: segments_<model>.json                                 │
│ 3 TRANSLATE   Google RPC→scrape, 25-seg batches, retries (sub/dub langs    │
│               in parallel when different)                                  │
│               cache: trans_<model>_<lang>_<srchash>_<tgt>.json             │
│ 4 SYNTHESIZE  edge-tts per segment → real WAV (or qwen), bounded async     │
│               cache: tts/<sha256>.wav  (per-segment, crash-resume safe)    │
│ 5 ASSEMBLE    align_segments (atempo fit + crossfade + trim)               │
│               → two-pass loudnorm → [optional ambient] → dub_final.wav     │
│               (or --no-tempo: overlay_dub replaces the track)              │
│ 6 SUBTITLES   write_srt → temp/<id>/subtitles.srt                          │
│ 7 RENDER      ffmpeg mux: stream-copy video (+ burn subs if any) + AAC     │
│               → output/Output_<mode>_<langs>_<id>.mp4                      │
└────────────────────────────────────────────────────────────────────────────┘
```

Every stage reports progress to the terminal and contributes to the final timing table.

### 3.1 Repo layout

```text
youtube_auto_dub/            # the package (all executable code)
tests/                       # pytest suite (31 tests, no network required)
scripts/generate_lang_map.py # dev-only tool: rebuilds language_map.json
.github/workflows/ci.yml     # CI: ruff + pytest on push/PR
pyproject.toml               # packaging, deps (av<19 pin), console script, ruff/pytest config
README.md                    # user-facing docs (install, usage, options, caching)
PROJECT_OVERVIEW.md          # THIS FILE — living architecture/overview doc
output/                      # final dubbed MP4s (gitignored)
temp/                        # per-run intermediates, swept after success (gitignored)
.cache/                      # downloads + transcription/translation/TTS caches (gitignored)
```

### 3.2 CLI surface (current)

| Flag | Meaning |
|---|---|
| `url` (positional) | YouTube URL |
| `-l/--lang` | target language for sub+dub (default `en`) |
| `-s/--sub-lang`, `-d/--dub-lang` | per-track language overrides |
| `--source-lang` | force the source language (skips Whisper detection) |
| `-m/--mode` | `sub`, `dub`, `both` (default `both`) |
| `-g/--gender` | voice gender `male`/`female` (default `female`) |
| `--model/--whisper` | Whisper size: tiny/base/small/medium/large (default `base`) |
| `-b/--browser` | cookies from browser (chrome/edge/firefox) for age-gated videos |
| `-e/--tts-engine` | `edge` (default) or `qwen` |
| `--voice` | Qwen persona (`narrator-m`, `young-f`, …) |
| `--voice-clone` | auto-clone voice from the source audio (Qwen only) |
| `--no-tempo` | disable tempo alignment (paste clips at original speed) |
| `--no-vad` | disable voice-activity detection |
| `--no-diarize` | disable speaker diarization (all segments → one voice) |
| `--speakers` | force exact speaker count for diarization (default: auto) |
| `--quality` | `fast` (defaults) or `studio` (small/medium Whisper, timing-fit, stems on, Qwen per-speaker clones) |
| `--bg-music` | preserve background audio (Demucs when installed, else HPSS) |
| `--lip-sync` | run `musetalk` or `wav2lip` CLI if on PATH; otherwise keep original picture |
| `-o/--output-dir` | output directory — must be inside the repo `output/` root (hard error otherwise) |
| `--version` | print version |
| `--dashboard` | start the live dashboard server and open the browser |
| `--demo` | run a short video then open the dashboard Live Run screen |

Startup checks: `ffmpeg` and `ffprobe` must be on PATH (clear error if not).

### 3.3 Disk layout / caching

```text
.cache/<video_id>/
  <video_id>.mp4            source video (re-download skipped)
  <video_id>.wav            source audio (16 kHz mono)
  <video_id>_16k.wav        normalized copy only when input wasn't already 16k
  segments_<model>.json     transcription cache (keyed by Whisper model)
  trans_<model>_<src>_<srchash>_<tgt>.json   translation cache (source-hash keyed)
  tts/<sha256>.wav          synthesized speech per segment (engine+voice+text keyed)
temp/<video_id>/            intermediates of the current run (cleaned after success)
output/Output_<mode>_<Langs>_<video_id>.mp4  final result
```

Env overrides: `YAD_CACHE_DIR`, `YAD_OUTPUT_DIR`, `YAD_TEMP_DIR`, `YAD_SAMPLE_RATE`,
`YAD_EXPORT_SR`, `YAD_AMBIENT_GAIN`, `YAD_TRANSLATE_*`.

---

## 4) FILE-BY-FILE RESPONSIBILITIES

Package `youtube_auto_dub/`:

| File | Responsibility |
|---|---|
| `__init__.py` | package marker and `__version__ = "2.0.0"` |
| `__main__.py` | enables `python -m youtube_auto_dub` → calls `command_line.main()` |
| `command_line.py` | argparse CLI (all flags above), `_check_ffmpeg()` startup gate, `_clean_temp()` sweep-after-success, dispatches to `pipeline.run()` |
| `console_ui.py` | Rich console wrapper (`Logger`: info/success/warning/error/step/header/status), forces UTF-8 stdout/stderr on Windows pipes |
| `settings.py` | single source of config: directory constants (env-overridable, resolved), tuning constants (VAD/Whisper/tempo/TTS/translate/FFmpeg), dataclasses `SubtitleSegment` / `VideoMetadata` / `ProjectContext` (with `save_cache`/`load_cache`), language-map path, voice personas |
| `downloader.py` | yt-dlp wrapper: 3 retries with backoff, `_safe_video_id()` sanitization, container-agnostic media discovery, metadata extraction, FFmpeg audio export (16 kHz mono, stderr surfaced) |
| `transcription.py` | Whisper ASR: `_load_model()` cache, `_ensure_16k()` normalization, `_vad_clip_times()` (VAD), `_segments_from_stream()` (confidence gates + word timestamps), `transcribe()`, `build_hint()` metadata prompt, `_scrub()` cleanup |
| `subtitles.py` | SRT parse/read (with `_confine` path guard), `_split_words()` gap-aware splitting, `_split_ratio()` proportional fallback, `refine_segments()` long-segment splitting |
| `translator.py` | `GoogleTranslator`: RPC `MkEWBc` client (correct `f.req` envelope) + scrape fallback, bounded retry/backoff, `translate()`, `translate_batch()` (delimiter batching + per-segment fallback + warning), typed `TranslationError`/`RateLimitError`, async context manager |
| `speech_synthesis.py` | `tts_cache_key()` (SHA-256), `pick_voice()` (lang→voice map), `speak_edge()` (edge-tts, retries/timeouts, MP3→real-WAV transcode via FFmpeg), `speak_qwen()` (chatterbox model, `asyncio.to_thread`), `resolve_persona()`, `auto_clone_voice()` |
| `audio_processing.py` | the audio kitchen: `probe_duration()`, `group_segments()`, `write_srt()` (confined, optional `[Speaker N]` prefix), `overlay_dub()` (replace track on silent timeline), `build_align_info()`, `_load_raw()` (soundfile fast path, FFmpeg fallback), `_stretch()` (atempo), `_crossfade()`, `_find_trim_point()`, `align_segments()` (budget fit, overlap warning), `_loudnorm_json()`/`_loudness()`, `_isolate_ambient()` (HPSS), `finalize_audio()` (two-pass loudnorm + ambient), `render_video()` (stream-copy vs burn-in, confined output, stderr surfaced) |
| `pipeline.py` | the orchestrator: `run(args)` — resolves languages/engine/device, enforces output confinement, runs the 7 stages (+ optional 2b diarize) with cache checks, parallel sub/dub translation, per-segment TTS cache + isolation, per-run temp dir, emits JSONL events per stage, assembles the timing table, writes run report, prints output path. Pure helpers extracted for testability: `_translation_plan()` (sub/dub reuse rules), `_translation_cache_key()`, `_transcribe_cached()`, `_translate_cached()`, `_resolve_voices()` |
| `language_map.json` | data: language code → Edge TTS voice names (male/female) |
| `events.py` | lightweight JSONL event sink — one file per run (video_id + timestamp), `emit()` appends stage start/progress/done/error records, `current_run_id()` for report linkage |
| `report.py` | writes `reports/<video_id>.json` + `.md` after each run (run id, URL, langs, stage timings, totals, segment/speaker counts, output path) |
| `speakers.py` | speaker diarization: resemblyzer VoiceEncoder embeddings per segment, greedy agglomerative clustering (cosine similarity threshold, max-speaker cap), `speaker_voices()` maps speaker id → Edge TTS voice, `pick_speaker_windows()` / `extract_speaker_refs()` cut clone samples |
| `timing_fit.py` | studio-only: character budget per language × duration, shorten dub lines so TTS fits the source slot |
| `lip_sync.py` | optional adapter: call `musetalk` or `wav2lip` if installed; never invents a mouth track |
| `dashboard/` | FastAPI server (`dashboard/server.py`) + React/Vite frontend (`dashboard/frontend/`): runs API, SSE event tail, media serving (original/dubbed audio, subtitles, output video), static SPA |

Tests (`tests/`):

| File | Covers |
|---|---|
| `test_settings.py` | dataclasses, path constants, lang-map path |
| `test_translator.py` | source==target skip, empty text, RPC parse, f.req envelope, retry, typed errors, context manager, batching |
| `test_audio_processing.py` | segment grouping limits, overlay REPLACES (not mixes), tempo budget, requires existing clips |
| `test_speech_synthesis.py` | voice lookup, fallback gender, cache key determinism/sensitivity |
| `test_downloader.py` | video-id sanitization (traversal/metachars) |
| `test_pipeline.py` | translation plan (sub/dub reuse rules), translation cache key, voice resolution (incl. the qwen `base_voice` regression) |

---

## 5) CURRENT STATE & LIMITATIONS

State:
- All stages implemented and end-to-end verified on real YouTube content
  (EN dub, DE dub, `--no-tempo`), with caching demonstrated (warm reruns ~3 s for a 19 s video).
- 31 unit tests, ruff clean; CI runs lint + tests on push.
- Repo is a standalone (non-fork) public repo: https://github.com/praann07/video-dubbing-studio
- `feat/mesmerizer-v3` (in progress): speaker diarization via resemblyzer (one voice per detected speaker, `[Speaker N]` SRT prefix), per-stage JSONL events sink, run reports (`reports/<id>.json` + `.md`), and a FastAPI + React dashboard (`--dashboard` / `--demo`). Diarization falls back to speaker 0 when resemblyzer is unavailable.

Known limitations (accepted, with upgrade path):
1. Translation depends on unofficial Google endpoints — retry/fallback in place; a
   keyed API (DeepL) would be an upgrade.
2. Speaker diarization uses resemblyzer (no token, CPU-friendly); pyannote would be
   better accuracy but needs an HF token. Diarization is on by default and falls back
   to one voice when resemblyzer is unavailable.
3. Tempo cap (1.35×/0.88×) can leave minor overlap/drift on extreme length mismatches;
   overlaps are warned about.
4. Background preservation uses HPSS (harmonic/percussive), not real voice/music
   separation; Demucs would be better but GPU-heavy.
5. Very long videos (2 h) need ~700 MB RAM for the assembly timeline and take a few
   minutes of Whisper time; fine on typical machines.
6. Qwen3-TTS voice cloning is opt-in and GPU-oriented.

---

## 6) CHANGE LOG

Format: `date — commit — one line`. Append only.

- 2026-12-18 — `5019e84`..HEAD — Milestones 2 & 3 complete: persistent `studio_segments.json`, Studio UI (`POST /api/runs`, `GET /api/system`, inline single-segment re-synth + re-mux), React frontend rebuild, zero-dep stdio MCP server (`youtube_auto_dub/mcp_server.py`), isolated `.venv-lipsync` worker (`scripts/lipsync_worker.py`, `scripts/setup_lipsync.py --cu128`).
- 2026-12-18 — `ef2b404`..HEAD — Milestone 1 implementation: `vram.py` (`sm_120` CUDA guard + `gpu_stage`), pre-ASR `isolate_stems` & `duck_ambient`, $F_0$ speaker gender detection in `speakers.py`, multi-backend `llm_client.py` (Gemini / Groq / local Ollama), closed-loop `critic.py` (Isochrony Critic + report metrics), wired in `pipeline.py` (85 tests passing, ruff clean).
- 2026-12-18 — (pending commit) — `--quality studio`: timing-fit dub lines, Demucs stem split with HPSS fallback, per-speaker clone refs, optional `--lip-sync` adapter; extras `[studio]`; tests for timing_fit / speaker windows / quality preset.
- 2026-12-18 — (pending commit) — bug-fix pass: fixed qwen `base_voice` NameError in TTS synth, corrected `n_detected_speakers` in reports, removed duplicate download event, extracted pure pipeline helpers (`_translation_plan`/`_translation_cache_key`/`_transcribe_cached`/`_translate_cached`/`_resolve_voices`) + `tests/test_pipeline.py` (13 tests, 44 total), fixed `--demo` to start the dashboard before the run, fixed `overflowY: auto` JSX crash in `LiveRun.jsx` (rebuilt dist), set `asyncio_default_fixture_loop_scope` to silence the pytest-asyncio warning.
- 2026-12-17 — (this file added) — `PROJECT_OVERVIEW.md` created as the living overview document.
- 2026-12-18 — (pending commit, feat/mesmerizer-v3) — speaker diarization (resemblyzer + per-speaker voices, `[Speaker N]` SRT prefix), JSONL events sink, run reports (`reports/<id>.json` + `.md`), FastAPI + React dashboard (`--dashboard`/`--demo`), new CLI flags `--no-diarize`/`--speakers`/`--dashboard`/`--demo`, `REPORTS_DIR` setting, `speaker` field on `SubtitleSegment`
- 2026-12-17 — `8cea951` — soundfile fast path in `_load_raw` (16 clips 0.013 s), E402 import fixes, hard-fail `--output-dir`, path-confinement guards.
- 2026-12-17 — `0adf781` — PyAV 19 pin (`av<19`), Google RPC `f.req` envelope fix (+test), UTF-8 console on Windows pipes.
- 2026-12-17 — `be3ba0d` — removed accidental `.cline` tooling from repo, ignored it.
- 2026-12-17 — `ab6e6e6` — split `transcription` into helpers, dropped VAD guard clips, typed translate errors + async CM, parallel sub/dub translation, per-run temp dir, ffmpeg startup check.
- 2026-12-17 — `4aab261` — sanitize remote video id, resolve ffmpeg paths, surface audio-extraction errors (+ `test_downloader`).
- 2026-12-17 — `5cd9277` — overlay_dub replaces original audio (+regression test), per-segment TTS isolation, Whisper confidence gates, yt-dlp retry, `--source-lang`, cache-key source hash.
- 2026-12-17 — `e4c7bf6` — humanized module/test filenames (cli→command_line, core→pipeline, …).
- 2026-12-17 — `32c3813` — real WAV from edge-tts, ffprobe duration fallback, event-loop-safe qwen, 16 kHz export, two-pass loudnorm, reviewer P0/P1 hardening.
- 2026-12-17 — `a280b8c` — TTS stage checkpointing, CPU-scaled concurrency, cleanup-on-success.
- 2026-12-17 — `52f3bec` — per-stage pipeline timing table + translate retry backoff.
- 2026-12-17 — `14317c1` — argparse `dest=` cleanup, legacy `main.py` removed.
- (earlier) — repo setup, refactors, README rewrite (pre-dates this log).

---

## 7) MAINTENANCE RULE

After every change request:
1. Implement the change in code.
2. Update the affected section(s) of this file and append one line to the Change Log.
3. Run `pytest` + `ruff`, then commit and push.

`skipped: separate diagram files and a docs site — this single file is the map. Add
more only when a reader actually needs them.`