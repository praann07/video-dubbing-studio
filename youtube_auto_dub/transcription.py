"""Speech-to-text with Whisper — VAD, prompt conditioning, resegmentation."""

import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import torch

from youtube_auto_dub.settings import (
    SR_WHISPER,
    VAD_MIN_SILENCE_MS,
    VAD_SPEECH_PAD_MS,
    VAD_THRESHOLD,
    WHISPER_BATCH,
    WHISPER_BEAM,
    WHISPER_COMPRESSION_RATIO_THRESHOLD,
    WHISPER_DEFAULT_MODEL,
    WHISPER_LOG_PROB_THRESHOLD,
    WHISPER_NO_SPEECH_THRESHOLD,
    WHISPER_TEMPERATURES,
    VideoMetadata,
    pick_whisper_compute_type,
)
from youtube_auto_dub.subtitles import refine_segments

_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
_FFPROBE = shutil.which("ffprobe") or "ffprobe"


def build_hint(meta: Optional[VideoMetadata]) -> Optional[str]:
    if not meta or not meta.title:
        return None
    parts = [meta.title]
    if meta.description:
        para = meta.description.split("\n\n")[0].strip()
        parts.append(para[:200])
    if meta.tags:
        parts.append(", ".join(meta.tags[:15]))
    prompt = ". ".join(parts)
    return prompt[:800] if len(prompt) > 800 else prompt


# ── Text cleanup ────────────────────────────────────────────────────────

_PHANTOM = re.compile(r"ترجمة\s+نانسي\s+قنقر")
_REP_CHAR = re.compile(r"(.)\1{2,}")
_REP_WORD = re.compile(r"\b(\S+)(?:\s+\1){2,}\b")


def _scrub(text: str) -> str:
    text = _PHANTOM.sub("", text)
    text = _REP_CHAR.sub(r"\1", text)
    text = _REP_WORD.sub(r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


# ── Whisper model cache ─────────────────────────────────────────────────

_MODEL_CACHE = {}


def _load_model(model_name: str, device: str):
    from faster_whisper import WhisperModel

    ct = pick_whisper_compute_type(device)
    key = f"{model_name}|{device}|{ct}"
    if key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[key] = WhisperModel(model_name, device=device, compute_type=ct)
        except ValueError:
            ct = "int8" if device == "cpu" else "int8_float16"
            key = f"{model_name}|{device}|{ct}"
            if key not in _MODEL_CACHE:
                _MODEL_CACHE[key] = WhisperModel(model_name, device=device, compute_type=ct)
    return _MODEL_CACHE[key]


def _ensure_16k(audio: Path) -> Path:
    if audio.suffix == ".wav" and _is_16k_mono(audio):
        return audio
    wav = audio.with_name(audio.stem + "_16k.wav")
    if not wav.exists():
        subprocess.run(
            [_FFMPEG, "-y", "-i", str(audio), "-ac", "1", "-ar", str(SR_WHISPER), "-sample_fmt", "s16", "-c:a", "pcm_s16le", str(wav)],
            check=True,
            capture_output=True,
        )
    return wav


def _vad_clip_times(model, samples, use_vad: bool) -> list:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    sr = model.feature_extractor.sampling_rate
    total = samples.shape[0]
    if not use_vad:
        return [{"start": 0, "end": total / sr}]
    clips = get_speech_timestamps(
        samples,
        VadOptions(
            max_speech_duration_s=model.feature_extractor.chunk_length,
            min_silence_duration_ms=VAD_MIN_SILENCE_MS,
            speech_pad_ms=VAD_SPEECH_PAD_MS,
            threshold=VAD_THRESHOLD,
        ),
    )
    if not clips:
        return [{"start": 0, "end": total / sr}]
    return [{"start": c["start"] / sr, "end": c["end"] / sr} for c in clips]


def _segments_from_stream(segs_gen) -> list:
    raw = []
    for seg in segs_gen:
        # Confidence gates: throw out music-only / hallucinated segments
        if getattr(seg, "no_speech_prob", 0.0) > WHISPER_NO_SPEECH_THRESHOLD:
            continue
        lp = getattr(seg, "avg_logprob", None)
        if lp is not None and lp < WHISPER_LOG_PROB_THRESHOLD:
            continue
        d = {"start": seg.start, "end": seg.end, "text": _scrub(seg.text.strip())}
        if seg.words:
            d["words"] = [{"word": w.word, "start": w.start, "end": w.end} for w in seg.words]
        raw.append(d)
    return raw


def transcribe(
    audio: Path,
    model_name: str = WHISPER_DEFAULT_MODEL,
    device: str = "cpu",
    language: Optional[str] = None,
    hint: Optional[str] = None,
    use_vad: bool = True,
    beam: int = None,
    batch: int = None,
):
    if beam is None:
        beam = WHISPER_BEAM
    if batch is None:
        batch = WHISPER_BATCH

    from faster_whisper import BatchedInferencePipeline
    from faster_whisper.audio import decode_audio

    model = _load_model(model_name, device)
    wav = _ensure_16k(audio)
    sr = model.feature_extractor.sampling_rate
    samples = decode_audio(str(wav), sampling_rate=sr)
    clip_sec = _vad_clip_times(model, samples, use_vad)

    pipe = BatchedInferencePipeline(model=model)
    kw = dict(
        batch_size=batch,
        language=language,
        beam_size=beam,
        word_timestamps=True,
        clip_timestamps=clip_sec,
        condition_on_previous_text=True,
        temperature=WHISPER_TEMPERATURES,
        compression_ratio_threshold=WHISPER_COMPRESSION_RATIO_THRESHOLD,
        log_prob_threshold=WHISPER_LOG_PROB_THRESHOLD,
        no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
    )
    if hint:
        kw["initial_prompt"] = hint

    segs_gen, info = pipe.transcribe(samples, **kw)
    detected = info.language or None

    raw = _segments_from_stream(segs_gen)

    del pipe
    if device == "cuda":
        torch.cuda.empty_cache()

    raw = [s for s in raw if s["text"].strip()]
    return refine_segments(raw), detected


def _is_16k_mono(path: Path) -> bool:
    try:
        res = subprocess.run(
            [
                _FFPROBE,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        parts = res.stdout.strip().split(",")
        return len(parts) == 2 and parts[0].strip() == str(SR_WHISPER) and parts[1].strip() == "1"
    except Exception:
        return False
