# Milestone 1: Studio Audio & Agentic Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `youtube-auto-dub` with RTX 50-series CUDA safety + VRAM lifecycle management, pre-ASR stem separation, sidechain-ducked background mixing, gender-aware diarization, context/glossary LLM translation, and a closed-loop Isochrony Critic that rewrites out-of-sync dub lines instead of truncating them.

**Architecture:** Keep `pipeline.py` as the single thin orchestrator while encapsulating GPU lifecycle (`vram.py`), multi-backend LLM access (`llm_client.py`), and the closed-loop duration critic (`critic.py`) as independently unit-testable modules. Every external backend (Demucs, Gemini/Groq/Ollama, Chatterbox) degrades cleanly to zero-key/CPU-safe fallbacks.

**Tech Stack:** Python 3.10+, PyTorch, faster-whisper, Demucs / librosa, resemblyzer, httpx, edge-tts, FFmpeg, pytest, ruff.

## Global Constraints

- Target hardware: Windows/Linux consumer laptop (verified target: RTX 5060 8 GB VRAM, 24 GB RAM; CPU fallback supported).
- Zero paid API keys required: optional `GEMINI_API_KEY` / `GROQ_API_KEY` -> local Ollama (`http://127.0.0.1:11434`) -> `GoogleTranslator` fallback.
- CWE-22 path confinement (`_confine`, `_safe_video_id`, `--output-dir` check) must remain enforced everywhere.
- Ruff line length 140 (`E, F, W, I`) and full offline `pytest tests/ -v` must pass after every task.

---

### Task 1: GPU VRAM Lifecycle & Blackwell (`sm_120`) Compatibility Guard (`vram.py`)

**Files:**
- Create: `youtube_auto_dub/vram.py`
- Modify: `youtube_auto_dub/pipeline.py`
- Test: `tests/test_vram.py`

**Interfaces:**
- Produces: `is_cuda_usable() -> tuple[bool, str]`, `select_device() -> str`, `gpu_stage(name: str, device: str)` context manager.

- [ ] **Step 1: Write failing tests in `tests/test_vram.py`**

```python
from unittest.mock import patch
from youtube_auto_dub.vram import gpu_stage, is_cuda_usable, select_device


def test_cuda_unusable_when_unavailable():
    with patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=False):
        ok, reason = is_cuda_usable()
        assert not ok
        assert "not available" in reason.lower()
        assert select_device() == "cpu"


def test_cuda_unusable_on_unsupported_sm_120():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_name", return_value="RTX 5060"),
        patch("youtube_auto_dub.vram.torch.cuda.get_arch_list", return_value=["sm_50", "sm_86", "sm_90"]),
    ):
        ok, reason = is_cuda_usable()
        assert not ok
        assert "sm_120" in reason
        assert select_device() == "cpu"


def test_cuda_usable_when_arch_supported():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_capability", return_value=(8, 6)),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_name", return_value="RTX 3060"),
        patch("youtube_auto_dub.vram.torch.cuda.get_arch_list", return_value=["sm_80", "sm_86", "sm_90"]),
    ):
        ok, _ = is_cuda_usable()
        assert ok
        assert select_device() == "cuda"


def test_gpu_stage_empties_cache_on_cuda():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.empty_cache") as empty_mock,
    ):
        with gpu_stage("whisper", "cuda"):
            pass
        empty_mock.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_vram.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'youtube_auto_dub.vram'`

- [ ] **Step 3: Implement `youtube_auto_dub/vram.py` and wire `select_device()` into `pipeline.py`**

Create `youtube_auto_dub/vram.py` with `is_cuda_usable()`, `select_device()`, `gpu_stage()`, and `release_caches()`. Update `pipeline.py` to call `select_device()` instead of raw `torch.cuda.is_available()`, logging a clear warning if CUDA capability is unsupported.

- [ ] **Step 4: Run tests & ruff**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_vram.py -v ; .\venv\Scripts\ruff.exe check .`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add youtube_auto_dub/vram.py youtube_auto_dub/pipeline.py tests/test_vram.py
git commit -m "feat(vram): add CUDA arch compatibility guard and VRAM lifecycle manager"
```

---

### Task 2: Pre-ASR Stem Separation & Sidechain Ambient Ducking (`audio_processing.py`)

**Files:**
- Modify: `youtube_auto_dub/settings.py` (add `AUDIO_AMBIENT_IDLE_GAIN`, `AUDIO_DUCK_SMOOTH_MS`)
- Modify: `youtube_auto_dub/audio_processing.py` (add `isolate_stems()`, `duck_ambient()`, integrate into `finalize_audio()`)
- Modify: `youtube_auto_dub/pipeline.py` (Stage 1b stem split before Transcribe/Diarize in `studio` or `--bg-music`)
- Test: `tests/test_audio_processing.py`

**Interfaces:**
- Produces: `isolate_stems(audio_path: Path, cache_dir: Path, device: str = "cpu") -> tuple[Path, Optional[Path]]`, `duck_ambient(dub_vocals: np.ndarray, ambient: np.ndarray, sr: int, active_gain: float, idle_gain: float) -> np.ndarray`.

- [ ] **Step 1: Write failing tests in `tests/test_audio_processing.py`**

Add `TestDuckAmbient` and `TestIsolateStems`:
- `test_duck_ambient_attenuates_during_speech_and_swells_in_silence`: create 2s vocal array (0–1s loud sine, 1–2s silence) and constant 1.0 ambient array; assert RMS of ducked ambient in `[0.1s, 0.9s]` is significantly lower than RMS in `[1.1s, 1.9s]`.
- `test_isolate_stems_uses_cached_files`: pre-create `<stem>_vocals.wav` and `<stem>_no_vocals.wav` (>1KB), verify `isolate_stems` returns them without running Demucs/HPSS.
- `test_isolate_stems_falls_back_when_demucs_and_hpss_missing`: mock Demucs and librosa unavailable, verify `(audio_path, None)` is returned cleanly.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_audio_processing.py -k "Duck or Isolate" -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `isolate_stems`, `duck_ambient`, and wire Stage 1b in `pipeline.py`**

- Update `Demucs` runner to save both `vocals.wav` and `no_vocals.wav` inside `gpu_stage("demucs", device)`.
- Implement vectorised RMS envelope + attack/release smoothing in `duck_ambient()` and call it inside `finalize_audio()` instead of static `amix weights=1 {ambient_gain}` when ambient stem is present.
- In `pipeline.py`, when `keep_bg` or `quality == "studio"`, run `isolate_stems()` before Step 2 (`Transcribe`) and pass `speech_audio_path` to `_transcribe_cached()` and `diarize()`, while still passing original/cached `ambient` stem to `finalize_audio()`.

- [ ] **Step 4: Run tests & ruff**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_audio_processing.py -v ; .\venv\Scripts\ruff.exe check .`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add youtube_auto_dub/settings.py youtube_auto_dub/audio_processing.py youtube_auto_dub/pipeline.py tests/test_audio_processing.py
git commit -m "feat(audio): pre-ASR stem isolation and speech-aware sidechain ducking"
```

---

### Task 3: Gender-Aware Speaker Diarization (`speakers.py`)

**Files:**
- Modify: `youtube_auto_dub/settings.py` (add `DIARIZE_GENDER_F0_THRESHOLD_HZ = 165.0`)
- Modify: `youtube_auto_dub/speakers.py` (add `_estimate_pitch_hz()`, `estimate_speaker_gender()`, update `speaker_voices()`)
- Modify: `youtube_auto_dub/pipeline.py` (pass `speaker_genders` into `_resolve_voices()`)
- Test: `tests/test_speakers.py`

**Interfaces:**
- Produces: `estimate_speaker_gender(audio_path: Path, segments: List[SubtitleSegment]) -> Dict[int, str]`, `speaker_voices(segments, lang, gender="female", speaker_genders=None) -> dict[int, str]`.

- [ ] **Step 1: Write failing tests in `tests/test_speakers.py`**

- Synthesize two clean 1-second 16kHz sine/harmonic WAV clips in `tmp_path`: speaker 0 at 115 Hz (male), speaker 1 at 215 Hz (female).
- Assert `estimate_speaker_gender()` returns `{0: "male", 1: "female"}`.
- Assert `speaker_voices(segs, "en", gender="female", speaker_genders={0: "male", 1: "female"})` assigns a male Edge voice to speaker 0 and a female Edge voice to speaker 1.

- [ ] **Step 2: Run tests to verify failure**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_speakers.py -v`
Expected: FAIL

- [ ] **Step 3: Implement pitch/gender estimator and update `speaker_voices()` + `pipeline.py`**

- Use numpy autocorrelation pitch detection in `[75 Hz, 320 Hz]` with periodicity check (works with zero extra dependencies, fast in pure numpy) or `librosa.yin` if preferred.
- Update `speaker_voices()` to cycle per gender pool (`used_per_gender[g]`) so two male speakers still get different male voices when `language_map.json` has multiple voices.

- [ ] **Step 4: Run tests & ruff**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_speakers.py tests/test_pipeline.py -v ; .\venv\Scripts\ruff.exe check .`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add youtube_auto_dub/settings.py youtube_auto_dub/speakers.py youtube_auto_dub/pipeline.py tests/test_speakers.py
git commit -m "feat(speakers): estimate F0 speaker gender for per-speaker voice selection"
```

---

### Task 4: Multi-Backend LLM Client & Context/Glossary Translator (`llm_client.py`)

**Files:**
- Create: `youtube_auto_dub/llm_client.py`
- Modify: `youtube_auto_dub/settings.py` (LLM env vars & defaults: `GEMINI_API_KEY`, `GROQ_API_KEY`, `YAD_OLLAMA_URL`, `YAD_OLLAMA_MODEL`, `YAD_LLM_BACKEND`)
- Modify: `youtube_auto_dub/command_line.py` (add `--llm-backend` flag: `auto|gemini|groq|ollama|none`)
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Produces: `LLMClient(backend="auto")`, `LLMClient.detect_backend() -> Optional[str]`, `LLMClient.build_translation_brief(...) -> dict`, `LLMClient.translate_segments(...) -> list[str]`, `LLMClient.rewrite_for_timing(...) -> list[str]`.

- [ ] **Step 1: Write failing tests in `tests/test_llm_client.py`**

- Test `detect_backend()` priority order (`gemini` when `GEMINI_API_KEY` set -> `groq` when `GROQ_API_KEY` set -> `ollama` when `/api/tags` returns models -> `None` when nothing available).
- Test `build_translation_brief()` parses valid JSON (including markdown code fences) and returns safe empty brief on invalid JSON.
- Test `translate_segments()` enforces exact length match with input segments, raises `LLMTranslationError` on length mismatch/HTTP error so caller can fall back cleanly.
- Test `rewrite_for_timing()` parses JSON array of rewritten strings for outlier segments.

- [ ] **Step 2: Run tests to verify failure**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_llm_client.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `youtube_auto_dub/llm_client.py`, settings, and CLI flag**

- Async `httpx.AsyncClient` talking to Gemini REST (`generateContent`), Groq OpenAI-compatible (`/chat/completions`), and Ollama (`/api/chat`) using clean JSON-mode prompts.
- Include helper `_extract_json(text: str)` that strips markdown code fences and parses JSON robustly.

- [ ] **Step 4: Run tests & ruff**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_llm_client.py -v ; .\venv\Scripts\ruff.exe check .`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add youtube_auto_dub/llm_client.py youtube_auto_dub/settings.py youtube_auto_dub/command_line.py tests/test_llm_client.py
git commit -m "feat(llm): add multi-backend LLM client (Gemini/Groq/Ollama) and context brief builder"
```

---

### Task 5: Closed-Loop Isochrony Critic (`critic.py`)

**Files:**
- Create: `youtube_auto_dub/critic.py`
- Modify: `youtube_auto_dub/settings.py` (`CRITIC_MIN_RATIO = 0.85`, `CRITIC_MAX_RATIO = 1.25`, `CRITIC_MAX_PASSES = 2`)
- Test: `tests/test_critic.py`

**Interfaces:**
- Produces: `TimingOutlier`, `CriticStats`, `find_timing_outliers(segments, wav_durations, slot_budgets, min_ratio, max_ratio) -> list[TimingOutlier]`, `run_isochrony_critic(...) -> CriticStats`.

- [ ] **Step 1: Write failing tests in `tests/test_critic.py`**

- `test_find_timing_outliers_identifies_over_and_under_budget`: verify ratio `< 0.85` tagged `"expand"` and `> 1.25` tagged `"shorten"`, while `[0.85, 1.25]` ignored.
- `test_critic_keeps_better_clip_monotonically`: mock synth returning a 4.0s WAV initially for a 2.0s slot (ratio 2.0), then LLM rewrites line and synth returns 2.1s WAV (ratio 1.05) -> kept! Also test reverse case where rewrite produces 5.0s WAV (worse) -> original 4.0s WAV kept!
- `test_critic_respects_max_passes_and_returns_stats`: verify `CriticStats` accurately counts `outliers_initial`, `rewritten`, `improved`, `outliers_final`, and mean absolute error reduction.

- [ ] **Step 2: Run tests to verify failure**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_critic.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `youtube_auto_dub/critic.py`**

- Computes real slot budgets (consistent with `audio_processing.align_segments`), measures synthesized WAV durations via `soundfile.info(path).duration`, batches outliers to `LLMClient.rewrite_for_timing()`, re-synthesizes rewritten segments via a passed `synth_fn`, compares `|new_ratio - 1.0| < |old_ratio - 1.0|`, updates `seg.translated_text_dub` + `seg.tts_audio_path` only when improved, and emits `events.emit("critic", "progress", ...)`.

- [ ] **Step 4: Run tests & ruff**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_critic.py -v ; .\venv\Scripts\ruff.exe check .`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add youtube_auto_dub/critic.py youtube_auto_dub/settings.py tests/test_critic.py
git commit -m "feat(critic): add closed-loop Isochrony Critic for duration-matched dub rewrites"
```

---

### Task 6: Pipeline Integration, Critic Telemetry in Reports, & Documentation Sync

**Files:**
- Modify: `youtube_auto_dub/pipeline.py`
- Modify: `youtube_auto_dub/report.py`
- Modify: `PROJECT_OVERVIEW.md`
- Modify: `README.md`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `vram.py`, `audio_processing.isolate_stems`, `speakers.estimate_speaker_gender`, `llm_client.LLMClient`, `critic.run_isochrony_critic`.
- Updates: `report.write(..., critic_stats=...)` includes `critic` summary in JSON & Markdown reports.

- [ ] **Step 1: Write failing tests in `tests/test_pipeline.py`**

- Test `_translate_cached()` / context translation path falls back cleanly to `GoogleTranslator` when `LLMClient` is unavailable or fails.
- Test `report.write(..., critic_stats=...)` serializes critic metrics into `reports/<video_id>.json` and `.md`.

- [ ] **Step 2: Run tests to verify failure**

Run: `.\venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v`
Expected: FAIL

- [ ] **Step 3: Wire M1 components in `pipeline.py` & `report.py`, update `PROJECT_OVERVIEW.md` & `README.md`**

- Integrate `LLMClient` brief + translation in Stage 3 (with cache key including backend/brief hash and automatic fallback to `GoogleTranslator`).
- Integrate `run_isochrony_critic()` right after initial Stage 4 synthesis when an LLM backend is available (falling back to `fit_dub_segments()` in `studio` mode only when `llm_backend == "none"`).
- Add critic stage timing + metrics to `report.write()` and Rich console summary.
- Update `PROJECT_OVERVIEW.md` & `README.md` to document the new M1 architecture, flags (`--llm-backend`), and `GEMINI_API_KEY` / `GROQ_API_KEY` / Ollama support.

- [ ] **Step 4: Run full test suite & linter**

Run: `.\venv\Scripts\python.exe -m pytest tests/ -v ; .\venv\Scripts\ruff.exe check .`
Expected: All tests PASS, ruff 0 errors.

- [ ] **Step 5: Commit & push**

```bash
git add youtube_auto_dub/ tests/ PROJECT_OVERVIEW.md README.md
git commit -m "feat(pipeline): wire M1 agentic core (vram, stems, gender, LLM, isochrony critic)"
git push origin feat/mesmerizer-v3
```
