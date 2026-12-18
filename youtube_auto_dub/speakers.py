"""Speaker diarization — resemblyzer embeddings → agglomerative clustering → per-speaker voice."""

import json
import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from youtube_auto_dub.settings import (
    DIARIZE_MAX_SPEAKERS,
    DIARIZE_SIMILARITY_THRESHOLD,
    LANG_MAP_PATH,
    SPEAKER_REF_MAX_DURATION,
    SPEAKER_REF_MIN_DURATION,
    SR_TTS,
    VOICE_MIN_FILE_SIZE,
    SubtitleSegment,
)

_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

log = logging.getLogger(__name__)


# ── Resemblyzer model cache ─────────────────────────────────────────────

_ENCODER = None


def _get_encoder():
    global _ENCODER
    if _ENCODER is None:
        try:
            from resemblyzer import VoiceEncoder

            _ENCODER = VoiceEncoder()
        except ImportError:
            raise ImportError("Install resemblyzer for speaker diarization: pip install resemblyzer")
    return _ENCODER


# ── Embedding extraction ────────────────────────────────────────────────


def _embed_segment(audio_path: Path, start: float, end: float, sr: int = 16000) -> Optional[np.ndarray]:
    """Extract a d-vector embedding for the [start, end] slice of audio_path."""
    try:
        import soundfile as sf
        from resemblyzer import preprocess_wav

        data, file_sr = sf.read(str(audio_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        s = int(start * file_sr)
        e = int(end * file_sr)
        clip = data[s:e]
        if len(clip) < file_sr * 0.5:  # skip clips shorter than 0.5 s
            return None
        wav = preprocess_wav(clip, source_sr=file_sr)
        encoder = _get_encoder()
        return encoder.embed_utterance(wav)
    except Exception as exc:
        log.debug("Embedding failed for %.2f-%.2f: %s", start, end, exc)
        return None


# ── Agglomerative clustering ────────────────────────────────────────────


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _cluster(embeddings: List[np.ndarray], threshold: float, max_speakers: int) -> List[int]:
    """
    Greedy agglomerative clustering: assign each embedding to the closest
    existing centroid if similarity >= threshold, else open a new cluster.
    Returns a label list parallel to `embeddings`.
    """
    if not embeddings:
        return []

    centroids: List[np.ndarray] = []
    counts: List[int] = []
    labels: List[int] = []

    for emb in embeddings:
        if not centroids:
            centroids.append(emb.copy())
            counts.append(1)
            labels.append(0)
            continue

        sims = [_cosine_sim(emb, c) for c in centroids]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= threshold and len(centroids) < max_speakers:
            # Update centroid as running mean
            n = counts[best_idx]
            centroids[best_idx] = (centroids[best_idx] * n + emb) / (n + 1)
            counts[best_idx] += 1
            labels.append(best_idx)
        elif sims[best_idx] >= threshold:
            labels.append(best_idx)
        elif len(centroids) < max_speakers:
            centroids.append(emb.copy())
            counts.append(1)
            labels.append(len(centroids) - 1)
        else:
            labels.append(best_idx)

    return labels


# ── Voice assignment ────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _load_lang_map() -> dict:
    with open(LANG_MAP_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_speaker_voice(speaker_id: int, lang: str, gender: str = "female") -> str:
    """
    Deterministic: speaker 0 → voices[0], speaker 1 → voices[1], etc.
    Cycles if there are more speakers than voices.
    Falls back to opposite gender if the requested gender has no voices.
    """
    data = _load_lang_map()
    if lang not in data:
        raise ValueError(f"Language {lang} not in language_map.json")
    voices = data[lang]["voices"].get(gender, [])
    if not voices:
        alt = "male" if gender == "female" else "female"
        voices = data[lang]["voices"].get(alt, [])
    if not voices:
        raise ValueError(f"No voices for {lang}")
    return voices[speaker_id % len(voices)]


# ── Public API ──────────────────────────────────────────────────────────


def diarize(
    segments: List[SubtitleSegment],
    audio_path: Path,
    n_speakers: Optional[int] = None,
    threshold: float = None,
    max_speakers: int = None,
) -> List[SubtitleSegment]:
    """
    Assign seg.speaker (int) to every segment in-place.
    Returns the same list for chaining.

    If resemblyzer is not installed or embedding fails for all segments,
    falls back to speaker=0 for everything (baseline still works).
    """
    if threshold is None:
        threshold = DIARIZE_SIMILARITY_THRESHOLD
    if max_speakers is None:
        max_speakers = n_speakers or DIARIZE_MAX_SPEAKERS

    log.info("Diarizing %d segments (max_speakers=%d)", len(segments), max_speakers)

    try:
        embeddings: List[Optional[np.ndarray]] = [
            _embed_segment(audio_path, seg.start, seg.end) for seg in segments
        ]
    except ImportError as exc:
        log.warning("Diarization skipped (%s); all segments → speaker 0", exc)
        for seg in segments:
            seg.speaker = 0
        return segments

    valid_idx = [i for i, e in enumerate(embeddings) if e is not None]
    if not valid_idx:
        log.warning("No valid embeddings; all segments → speaker 0")
        for seg in segments:
            seg.speaker = 0
        return segments

    valid_embs = [embeddings[i] for i in valid_idx]

    # If caller specified exact speaker count, use it; otherwise auto-detect
    if n_speakers:
        eff_threshold = threshold
        eff_max = n_speakers
    else:
        eff_threshold = threshold
        eff_max = max_speakers

    labels = _cluster(valid_embs, eff_threshold, eff_max)

    # Map back to full segment list; segments with no embedding get speaker 0
    label_map = {idx: lbl for idx, lbl in zip(valid_idx, labels)}
    for i, seg in enumerate(segments):
        seg.speaker = label_map.get(i, 0)

    n_detected = len(set(labels))
    log.info("Detected %d speaker(s)", n_detected)
    return segments


def speaker_voices(segments: List[SubtitleSegment], lang: str, gender: str = "female") -> dict[int, str]:
    """Return {speaker_id: voice_name} for all unique speakers in segments."""
    ids = sorted({seg.speaker for seg in segments if seg.speaker is not None})
    return {sid: get_speaker_voice(sid, lang, gender) for sid in ids}


def pick_speaker_windows(
    segments: List[SubtitleSegment],
    min_dur: float = SPEAKER_REF_MIN_DURATION,
    max_dur: float = SPEAKER_REF_MAX_DURATION,
) -> Dict[int, Tuple[float, float]]:
    """Longest usable [start, end] window per speaker, capped at max_dur."""
    by_spk: Dict[int, List[SubtitleSegment]] = {}
    for seg in segments:
        sid = 0 if seg.speaker is None else seg.speaker
        by_spk.setdefault(sid, []).append(seg)

    windows: Dict[int, Tuple[float, float]] = {}
    for sid, segs in by_spk.items():
        best = max(segs, key=lambda s: s.duration)
        if best.duration < min_dur:
            continue
        end = min(best.end, best.start + max_dur)
        windows[sid] = (best.start, end)
    return windows


def extract_speaker_refs(
    segments: List[SubtitleSegment],
    audio_path: Path,
    dest_dir: Path,
    min_dur: float = SPEAKER_REF_MIN_DURATION,
    max_dur: float = SPEAKER_REF_MAX_DURATION,
) -> Dict[int, Path]:
    """Cut a short reference WAV per speaker from the source audio (for cloning)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    refs: Dict[int, Path] = {}
    for sid, (start, end) in pick_speaker_windows(segments, min_dur, max_dur).items():
        dest = dest_dir / f"spk_{sid}.wav"
        if dest.exists() and dest.stat().st_size >= VOICE_MIN_FILE_SIZE:
            refs[sid] = dest
            continue
        res = subprocess.run(
            [
                _FFMPEG,
                "-y",
                "-i",
                str(audio_path),
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-ar",
                str(SR_TTS),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(dest),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and dest.exists() and dest.stat().st_size >= VOICE_MIN_FILE_SIZE:
            refs[sid] = dest
        else:
            log.warning("Speaker %s ref extract failed: %s", sid, (res.stderr or "")[-200:])
    return refs
