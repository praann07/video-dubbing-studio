# Studio Dubbing v4 ("Mesmerizer") — End-to-End Design Specification

**Date:** 2026-12-18  
**Branch:** `feat/mesmerizer-v3`  
**Target Hardware:** Consumer Windows/Linux laptop (verified target: NVIDIA RTX 5060 Laptop GPU, 8 GB VRAM, 24 GB RAM; CPU fallback supported)  
**API Cost Constraint:** Zero paid API keys required (optional free-tier `GEMINI_API_KEY` / `GROQ_API_KEY`, local Ollama fallback, `GoogleTranslator` fallback)

---

## 1. Goal & Product Vision

Transform `youtube-auto-dub` from a linear CLI script into a **bulletproof, self-correcting AI dubbing studio** that delivers studio-grade audio timing, speaker fidelity, and interactive control on consumer hardware:

1. **"Same video, same energy"** — clean vocal/music separation *before* ASR and diarization, plus speech-aware sidechain ducking when remixing the original background track.
2. **Closed-loop agentic translation** — an **Isochrony Critic Loop** (Translate $\rightarrow$ Synthesize $\rightarrow$ Measure actual WAV duration $\rightarrow$ LLM paraphrase outliers $\rightarrow$ Re-synthesize) replaces destructive sentence truncation.
3. **Speaker- and gender-aware voices** — per-speaker diarization with fundamental-frequency ($F_0$) gender estimation and optional voice cloning.
4. **8 GB VRAM resilience** — explicit `gpu_stage()` lifecycle unloading and RTX 50-series (`sm_120`) CUDA compatibility checks so heavy models never OOM or crash silently.
5. **Interactive Studio & Lip-Sync** — delivered across 3 cleanly scoped milestones so every milestone produces working, tested software.

---

## 2. Three-Milestone Roadmap

| Milestone | Scope | Deliverable |
|---|---|---|
| **M1: Studio Audio & Agentic Core** | VRAM manager (`gpu_stage` + Blackwell compat check), pre-ASR Demucs stem separation, sidechain-ducked ambient mixing, $F_0$ speaker gender estimation, multi-backend `LLMClient` (Gemini / Groq / Ollama), Context/Glossary builder, **Isochrony Critic Loop**, critic telemetry in events & reports | Bulletproof CLI pipeline with measurable sync & audio upgrades |
| **M2: Interactive Studio UI & MCP** | FastAPI background job runner (`POST /api/runs`), React URL launcher + preset configurator, live critic-rewrite feed, inline segment transcript/translation editor with single-clip re-synth & re-mux, A/B player, optional FastMCP stdio server (`dub_video`, `get_report`, `rewrite_segment`) | Full-stack product operable from browser or AI client |
| **M3: Isolated Lip-Sync Worker** | Setup script & isolated `.venv-lipsync` worker for Wav2Lip / MuseTalk 1.5 (plus `torch cu128` verification for `sm_120`), chunked VRAM-safe face rendering | Out-of-the-box local lip-sync without dependency conflicts |

This specification locks the architecture for the full system and details **Milestone 1** for immediate implementation.

---

## 3. Milestone 1 Architecture & Data Flow

```text
YouTube URL
   │
   ▼
[1. Download] (downloader.py)
   │  yt-dlp -> .cache/<id>/<id>.mp4 + raw 16 kHz mono WAV
   ▼
[1b. Pre-ASR Stem Split] (audio_processing.py + vram.py) [when --bg-music / studio]
   │  gpu_stage("demucs") -> vocals.wav + no_vocals.wav (Demucs -> HPSS -> raw fallback)
   ▼
[2. Transcribe] (transcription.py + vram.py)
   │  gpu_stage("whisper") on clean vocals.wav -> word timestamps + segments_<model>.json
   ▼
[2b. Diarize & Gender Tag] (speakers.py)
   │  resemblyzer clustering + YIN/autocorr F0 median -> Speaker ID + "male"/"female"
   ▼
[3. Context Agent + Translation] (llm_client.py / translator.py)
   │  Glossary/tone brief -> context-aware translation (Gemini -> Groq -> Ollama -> Google)
   ▼
[4. Synthesize + Isochrony Critic Loop] (speech_synthesis.py + critic.py)
   │  Synthesize clips -> measure actual WAV duration vs slot duration
   │  Outliers outside [0.85x, 1.25x] -> LLM paraphrases to target budget -> Re-synth (<= 2 passes)
   │  Emit critic telemetry -> keep closer-to-1.0x version
   ▼
[5. Assemble + Ducked Mix] (audio_processing.py)
   │  Gentle atempo + crossfade + 2-pass loudnorm + sidechain-ducked ambient mix -> dub_final.wav
   ▼
[6-7. Subtitles + Render + Report] (audio_processing.py, report.py, events.py)
   │  Mux / burn SRT -> output/Output_<mode>_<langs>_<id>.mp4 + reports/<id>.json & .md
```

---

## 4. Milestone 1 Component Specifications

### 4.1 GPU Lifecycle & Blackwell Compatibility (`youtube_auto_dub/vram.py`)
- `is_cuda_usable() -> tuple[bool, str]`: Checks `torch.cuda.is_available()` and verifies device compute capability `(major, minor)` against `torch.cuda.get_arch_list()` (catching RTX 50-series `sm_120` running on older `cu121` wheels). Returns `(False, reason)` instead of letting downstream kernels crash.
- `gpu_stage(name: str, device: str)`: Context manager that logs VRAM start/end and, on exit, runs `gc.collect()` and `torch.cuda.empty_cache()` (when `device.startswith("cuda")`).
- `release_object(obj)` helper to drop cached module-level model references between stages when VRAM is tight.

### 4.2 Pre-ASR Stem Separation & Sidechain Ducking (`youtube_auto_dub/audio_processing.py`)
- `isolate_stems(audio_path: Path, cache_dir: Path, device: str = "cpu") -> tuple[Path, Optional[Path]]`:
  - Cached under `<cache_dir>/<stem>_vocals.wav` and `<cache_dir>/<stem>_no_vocals.wav`.
  - Runs Demucs (`htdemucs --two-stems=vocals`, inside `gpu_stage("demucs", device)`) if installed; falls back to `librosa` HPSS for accompaniment; if neither is available, returns `(audio_path, None)`.
- `duck_ambient(dub_vocals: np.ndarray, ambient: np.ndarray, sr: int, ...) -> np.ndarray`:
  - Computes 50 ms frame RMS envelope of `dub_vocals`, smooths with attack/release, and applies dynamic gain to `ambient`: `YAD_AMBIENT_GAIN` (default `0.15`) during active speech, swelling smoothly up to `YAD_AMBIENT_IDLE_GAIN` (default `0.45`) during speech pauses.
  - Integrated into `finalize_audio()` when `mix_ambient=True`.

### 4.3 Gender-Aware Diarization (`youtube_auto_dub/speakers.py`)
- `estimate_speaker_gender(audio_path: Path, segments: list[SubtitleSegment]) -> dict[int, str]`:
  - Uses `librosa.yin` (when `librosa` is installed) or numpy autocorrelation $F_0$ on voiced frames per speaker's segments.
  - Median $F_0 < 165\text{ Hz} \rightarrow \text{"male"}$, $\ge 165\text{ Hz} \rightarrow \text{"female"}$; falls back to `None` when pitch cannot be estimated reliably.
- `speaker_voices(segments, lang, gender="female", speaker_genders=None) -> dict[int, str]`:
  - Picks each speaker's voice from `language_map.json` using `speaker_genders.get(sid, gender)` and cycles within that gender's pool so distinct speakers with the same gender still get distinct voices when available.

### 4.4 Multi-Backend LLM Client (`youtube_auto_dub/llm_client.py`)
- `LLMClient` (async `httpx.AsyncClient` with bounded timeouts & retries):
  - Provider auto-detection order:
    1. `gemini` if `GEMINI_API_KEY` is set (`generativelanguage.googleapis.com`, model `YAD_GEMINI_MODEL` default `gemini-2.5-flash`).
    2. `groq` if `GROQ_API_KEY` is set (`api.groq.com/openai/v1/chat/completions`, model `YAD_GROQ_MODEL` default `llama-3.3-70b-versatile`).
    3. `ollama` if local Ollama (`YAD_OLLAMA_URL` default `http://127.0.0.1:11434`) responds on `/api/tags` with at least one model (prefers `YAD_OLLAMA_MODEL` or first available tag).
  - Explicit `--llm-backend` (`auto|gemini|groq|ollama|none`) override in CLI/settings.
- `build_translation_brief(metadata, texts, source_lang, target_lang) -> dict`:
  - Produces `{"topic": str, "tone": str, "glossary": dict[str, str]}` from metadata + transcript sample; cached in `<project_dir>/brief_<src>_<tgt>.json`.
- `translate_segments_llm(segments, brief, source_lang, target_lang) -> list[str]`:
  - Translates batches with speaker labels, slot duration hints (`target_chars`), and glossary constraints; parses strict JSON array response with fallback to `GoogleTranslator` on parse/network error.

### 4.5 Isochrony Critic Loop (`youtube_auto_dub/critic.py`)
- Pure measurement helper `find_timing_outliers(segments, wav_durations, slot_budgets, min_ratio=0.85, max_ratio=1.25) -> list[Outlier]`:
  - Computes `ratio = wav_duration / slot_budget` for each synthesized segment.
- Closed-loop `run_isochrony_critic(...) -> CriticStats`:
  - Up to `CRITIC_MAX_PASSES` (default `2`), asks `LLMClient.rewrite_for_timing(...)` to naturally condense or expand only outlier lines (with exact `actual_s`, `target_s`, and `brief` context).
  - Re-synthesizes only rewritten segments; measures new WAV duration; keeps whichever clip (`original` or `rewritten`) has `|ratio - 1.0|` smaller.
  - Emits `events.emit("critic", "progress", ...)` and returns `CriticStats(checked, outliers_initial, rewritten, improved, outliers_final, mean_abs_ratio_err_before, mean_abs_ratio_err_after)` stored in `reports/<video_id>.json` and `.md`.
  - When no LLM is available (`backend == "none"`), falls back gracefully to `timing_fit.fit_dub_segments()` in `studio` mode.

---

## 5. Error Handling & Reliability Guarantees

- **CUDA `sm_120` safety:** Incompatible PyTorch wheels warn clearly with the `cu128` install command and automatically route Whisper/Demucs/Qwen to CPU rather than crashing mid-run.
- **No silent regressions:** LLM network/JSON failures automatically fall back per-batch to `GoogleTranslator` (which already aborts loudly if translation completely fails).
- **Monotonic critic safety:** Rewritten TTS audio is only accepted if its duration ratio is strictly closer to `1.0` than the first synthesis pass.
- **Existing security invariants preserved:** CWE-22 path confinement (`_confine`, `_safe_video_id`, `--output-dir` confinement) remains enforced.

---

## 6. Testing Strategy (Offline, Deterministic)

All new M1 units must pass completely offline (mocking `httpx`, `torch.cuda`, and `soundfile` WAVs where needed):
- `tests/test_vram.py`: `sm_120` arch mismatch detection, `gpu_stage` cleanup behavior.
- `tests/test_llm_client.py`: backend auto-selection (`gemini` / `groq` / `ollama` / `none`), brief JSON parsing, malformed LLM output fallback.
- `tests/test_critic.py`: outlier detection math, monotonic keep-best rule, max-pass bound, critic telemetry stats.
- `tests/test_speakers.py`: $F_0$ gender classification (low pitch -> male, high pitch -> female) and per-speaker gendered voice assignment.
- `tests/test_audio_processing.py`: sidechain ducking attenuates ambient during speech and recovers during silence, pre-ASR stem caching fallback.
- Full `pytest tests/ -v` + `ruff check .` must be green after every task.
