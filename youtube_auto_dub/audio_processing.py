"""Audio processing pipeline: mixing, tempo alignment, loudness, background."""

import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from youtube_auto_dub.console_ui import console
from youtube_auto_dub.settings import (
    AUDIO_AMBIENT_IDLE_GAIN,
    AUDIO_CROSSFADE_IN_MS,
    AUDIO_CROSSFADE_OUT_MS,
    AUDIO_DEFAULT_AMBIENT_GAIN,
    AUDIO_DUCK_SMOOTH_MS,
    AUDIO_FINAL_FADE_MS,
    AUDIO_FINAL_PAD_MS,
    AUDIO_HPSS_KERNEL,
    AUDIO_HPSS_MARGIN,
    AUDIO_LOUDNESS_CEIL,
    AUDIO_LOUDNESS_TARGET,
    AUDIO_SILENCE_FLOOR_DB,
    AUDIO_SILENCE_FRAME_MS,
    AUDIO_TRIM_BACKOFF,
    CACHE_DIR,
    FFMPEG_AUDIO_CODEC,
    FFMPEG_MUX_VIDEO_CODEC,
    FFMPEG_VIDEO_CODEC,
    OUTPUT_DIR,
    SEGMENT_GAP_THRESHOLD,
    SEGMENT_MAX_DURATION,
    SR_TTS,
    SUBTITLE_MAX_CHARS,
    TEMP_DIR,
    TEMPO_GAP_MS,
    TEMPO_MAX_SPEED,
    TEMPO_OVERBUDGET_RATIO,
    TEMPO_SLOWDOWN_DIVISOR,
    TEMPO_SLOWDOWN_FLOOR,
    TEMPO_TAIL_SECONDS,
    TEMPO_UNDERBUDGET_RATIO,
    SubtitleSegment,
)

_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
_FFPROBE = shutil.which("ffprobe") or "ffprobe"

_ALLOWED_ROOTS = (TEMP_DIR, CACHE_DIR, OUTPUT_DIR)


def _confine(path: Path) -> Path:
    """Resolve path and assert it stays within pipeline-owned directories (CWE-22)."""
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root) for root in _ALLOWED_ROOTS):
        raise ValueError(f"Path traversal blocked: {resolved} is outside allowed directories")
    return resolved

log = logging.getLogger(__name__)
SR = SR_TTS


# ── Media probing ─────────────────────────────────────────────────────


def probe_duration(path: Path) -> float:
    """Actual media duration via ffprobe; 0.0 when unknown (yt-dlp can omit it)."""
    if not path.exists():
        return 0.0
    res = subprocess.run(
        [
            _FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


# ── Audio chunking ──────────────────────────────────────────────────────


def group_segments(raw: list[dict]) -> list[SubtitleSegment]:
    if not raw:
        return []

    def emit(buf: list[dict]) -> SubtitleSegment:
        return SubtitleSegment(
            start=buf[0]["start"],
            end=buf[-1]["end"],
            source_text=" ".join(s["text"] for s in buf).strip(),
        )

    def fits(buf: list[dict], cur: dict) -> bool:
        gap = cur["start"] - buf[-1]["end"]
        dur = cur["end"] - buf[0]["start"]
        text_len = len(" ".join(s["text"] for s in buf)) + 1 + len(cur["text"])
        return gap <= SEGMENT_GAP_THRESHOLD and dur <= SEGMENT_MAX_DURATION and text_len <= SUBTITLE_MAX_CHARS

    out, buf = [], [raw[0]]
    for cur in raw[1:]:
        if fits(buf, cur):
            buf.append(cur)
        else:
            out.append(emit(buf))
            buf = [cur]
    if buf:
        out.append(emit(buf))
    console.step(f"Grouped {len(out)} segments")
    return out


# ── SRT output ──────────────────────────────────────────────────────────


def _stamp(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list[SubtitleSegment], path: Path, show_speaker: bool = False):
    path = _confine(path)
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            txt = seg.translated_text_sub or seg.source_text
            if show_speaker and seg.speaker is not None:
                txt = f"[Speaker {seg.speaker + 1}] {txt}"
            f.write(f"{i}\n{_stamp(seg.start)} --> {_stamp(seg.end)}\n{txt}\n\n")


# ── Simple overlay mixing ───────────────────────────────────────────────


def overlay_dub(source_audio: Path, segments: list[SubtitleSegment], output: Path):
    """Paste translated speech at source timestamps, REPLACING the original track.

    No tempo alignment (--no-tempo path): clips keep their natural speed and
    the source audio is not mixed underneath.
    """
    dur = probe_duration(source_audio) or max((seg.end for seg in segments), default=0.0)
    total = max(int(dur * SR), 1)
    timeline = np.zeros(total, dtype=np.float32)
    for seg in segments:
        if seg.tts_audio_path and seg.tts_audio_path.exists():
            clip = _load_raw(seg.tts_audio_path, SR)
            i = int(seg.start * SR)
            n = min(len(clip), total - i)
            if n > 0:
                timeline[i : i + n] += clip[:n]
    pk = np.max(np.abs(timeline))
    if pk > 1.0:
        timeline /= pk
    sf.write(output, timeline.astype(np.float32), SR)


def build_align_info(segments: list[SubtitleSegment]) -> list[dict]:
    """Tempo budget input: target_dur is the source slot, not the TTS length.

    Using the TTS length here would make budget >= actual always, so the
    speed-up branch could never fire and long clips would overlap.
    """
    return [{"start": seg.start, "target_dur": seg.duration, "wav_path": seg.tts_audio_path} for seg in segments]


# ── Tempo alignment engine ──────────────────────────────────────────────


def _load_raw(wav_path: Path, sr: int) -> np.ndarray:
    """Decode to mono float32 at `sr`.

    Fast path: soundfile when the file already matches the rate (all TTS clips
    are written at SR_TTS), avoiding one ffmpeg spawn per segment. Falls back
    to a single ffmpeg call only for resampling or exotic containers.
    """
    try:
        data, file_sr = sf.read(str(wav_path), dtype="float32")
        if file_sr == sr:
            return data.mean(axis=1) if data.ndim > 1 else data
    except Exception:
        pass
    res = subprocess.run(
        [_FFMPEG, "-y", "-i", str(wav_path), "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(res.stdout, dtype=np.float32)


def _stretch(wav_path: Path, factor: float, dst: Path, sr: int):
    filts = []
    r = factor
    while r > 100.0:
        filts.append("atempo=100.0")
        r /= 100.0
    while r < 0.5:
        filts.append("atempo=0.5")
        r /= 0.5
    filts.append(f"atempo={r:.6f}")
    subprocess.run(
        [_FFMPEG, "-y", "-i", str(wav_path), "-filter:a", ",".join(filts), "-ar", str(sr), "-ac", "1", str(dst)],
        capture_output=True,
        check=True,
    )
    return sf.read(dst, dtype="float32")[0]


def _crossfade(
    audio: np.ndarray,
    sr: int,
    fin_ms: int = AUDIO_CROSSFADE_IN_MS,
    fout_ms: int = AUDIO_CROSSFADE_OUT_MS,
) -> np.ndarray:
    a = audio.copy()
    n = len(a)
    fi = min(int(sr * fin_ms / 1000), n // 2)
    if fi >= 2:
        a[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi))).astype(np.float32)
    fo = min(int(sr * fout_ms / 1000), n // 2)
    if fo >= 2:
        a[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo))).astype(np.float32)
    return a


def _find_trim_point(
    audio: np.ndarray,
    sr: int,
    budget: int,
    floor_db: float = AUDIO_SILENCE_FLOOR_DB,
) -> int:
    fl = int(sr * AUDIO_SILENCE_FRAME_MS / 1000)
    nf = len(audio) // fl
    if nf == 0:
        return budget
    eng = np.sqrt(np.mean(audio[: nf * fl].reshape(nf, fl) ** 2, axis=1))
    thresh = 10 ** (floor_db / 20.0)
    bf = min(budget // fl, len(eng))
    backoff_start = max(int(bf * AUDIO_TRIM_BACKOFF), 1)
    for i in range(bf - 1, backoff_start, -1):
        if eng[i] < thresh:
            return (i + 1) * fl
    region = eng[backoff_start:bf]
    if len(region) > 0:
        return (int(np.argmin(region)) + backoff_start + 1) * fl
    return budget


def align_segments(
    seg_info: list[dict],
    source_duration: float,
    output: Path,
    max_speed: float = None,
    gap_ms: int = None,
) -> Path:
    sr = SR
    if max_speed is None:
        max_speed = TEMPO_MAX_SPEED
    if gap_ms is None:
        gap_ms = TEMPO_GAP_MS
    tail = TEMPO_TAIL_SECONDS
    total = int((source_duration + tail) * sr)
    timeline = np.zeros(total, dtype=np.float32)

    valid = sorted([s for s in seg_info if s.get("wav_path") and s["wav_path"].exists()], key=lambda s: s["start"])

    prev_end = 0
    for i, s in enumerate(valid):
        raw = _load_raw(s["wav_path"], sr)
        actual = len(raw) / sr
        if actual <= 0:
            continue
        start_samp = int(s["start"] * sr)
        if start_samp < prev_end:
            log.warning("Overlapping segment at %.2fs (previous ended %.2fs); clips will add", s["start"], prev_end / sr)
        is_last = i + 1 >= len(valid)
        budget = max(
            (valid[i + 1]["start"] - s["start"] - gap_ms / 1000) if not is_last else (source_duration - s["start"]),
            s.get("target_dur", actual),
        )
        budget = max(budget, 0.05)  # guard: overlapping/zero-length slots must not divide by zero
        ratio = actual / budget

        if ratio > TEMPO_OVERBUDGET_RATIO:
            audio = _stretch(s["wav_path"], min(ratio, max_speed), Path(str(s["wav_path"]).replace(".wav", "_sped.wav")), sr)
        elif ratio < TEMPO_UNDERBUDGET_RATIO:
            target = max(ratio / TEMPO_SLOWDOWN_DIVISOR, TEMPO_SLOWDOWN_FLOOR)
            if target < 0.95:
                audio = _stretch(s["wav_path"], target, Path(str(s["wav_path"]).replace(".wav", "_slow.wav")), sr)
            else:
                audio = raw
        else:
            audio = raw

        if is_last:
            clip = int((budget + tail) * sr)
            if len(audio) > clip:
                audio = audio[: _find_trim_point(audio, sr, clip)]
                audio = _crossfade(audio, sr, AUDIO_CROSSFADE_IN_MS, 150)
            else:
                audio = _crossfade(audio, sr, AUDIO_CROSSFADE_IN_MS, 200)
        else:
            audio = _crossfade(audio, sr)

        end = min(start_samp + len(audio), total)
        seg_len = end - start_samp
        if seg_len > 0:
            timeline[start_samp:end] += audio[:seg_len]
            prev_end = max(prev_end, end)

    orig = int(source_duration * sr)
    nz = np.nonzero(timeline)[0]
    ce = int(nz[-1]) + 1 if len(nz) else orig
    tf = min(int(sr * AUDIO_FINAL_FADE_MS / 1000), ce // 2)
    if tf >= 2:
        timeline[ce - tf : ce] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tf))).astype(np.float32)
    pe = min(max(ce + int(sr * AUDIO_FINAL_PAD_MS / 1000), orig), total)
    timeline = timeline[:pe]
    pk = np.max(np.abs(timeline))
    if pk > 1.0:
        timeline /= pk
    sf.write(output, timeline, sr)
    return output


# ── Loudness matching ───────────────────────────────────────────────────


def _loudnorm_json(path: Path) -> dict:
    res = subprocess.run(
        [_FFMPEG, "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    m = re.search(r'\{[^}]+"input_i"[^}]+\}', res.stderr, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group())
    except (ValueError, TypeError):
        return {}


def _loudness(path: Path) -> float:
    return float(_loudnorm_json(path).get("input_i", -24.0))


def _run_demucs_stems(
    audio_path: Path,
    vocals_out: Path,
    ambient_out: Path,
    device: str = "cpu",
) -> tuple[Path | None, Path | None]:
    """Facebook Demucs two-stem split returning (vocals_path, no_vocals_path)."""
    try:
        import demucs  # noqa: F401
    except ImportError:
        return None, None
    from youtube_auto_dub.vram import gpu_stage

    work = ambient_out.parent / "demucs_work"
    work.mkdir(parents=True, exist_ok=True)
    with gpu_stage("demucs", device):
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "demucs",
                "--two-stems=vocals",
                "-n",
                "htdemucs",
                "-d",
                "cuda" if str(device).startswith("cuda") else "cpu",
                "-o",
                str(work),
                str(audio_path),
            ],
            capture_output=True,
            text=True,
        )
    if res.returncode != 0:
        log.warning("demucs failed: %s", (res.stderr or res.stdout)[-400:])
        return None, None
    no_vocals = list(work.rglob("no_vocals.wav"))
    vocals = list(work.rglob("vocals.wav"))
    if not no_vocals:
        return None, None
    shutil.copy2(no_vocals[0], ambient_out)
    if vocals:
        shutil.copy2(vocals[0], vocals_out)
    return (vocals_out if vocals_out.exists() else None), ambient_out


def _run_demucs(audio_path: Path, out: Path, device: str = "cpu") -> Path | None:
    """Facebook Demucs accompaniment stem (backwards-compatible wrapper)."""
    vocals_cache = audio_path.with_name(f"{audio_path.stem}_vocals.wav")
    _, ambient = _run_demucs_stems(audio_path, vocals_cache, out, device=device)
    return ambient


def _isolate_hpss(audio_path: Path, out: Path, sr: int) -> Path | None:
    try:
        import librosa

        y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
        S = librosa.stft(y)
        H, P = librosa.decompose.hpss(np.abs(S), kernel_size=AUDIO_HPSS_KERNEL, margin=AUDIO_HPSS_MARGIN)
        bg = librosa.istft(S * (P / (H + P + 1e-10)), length=len(y))
        sf.write(out, bg, sr)
        return out
    except Exception as exc:
        log.warning("HPSS isolation failed: %s", exc)
        return None


def isolate_stems(audio_path: Path, cache_dir: Path, device: str = "cpu") -> tuple[Path, Path | None]:
    """Split source audio into (speech_path, ambient_path) before ASR & diarization.

    Uses cached Demucs stems when present; falls back to HPSS ambient or raw audio.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    vocals_cache = cache_dir / f"{audio_path.stem}_vocals.wav"
    ambient_cache = cache_dir / f"{audio_path.stem}_no_vocals.wav"

    if vocals_cache.exists() and vocals_cache.stat().st_size > 1024 and ambient_cache.exists() and ambient_cache.stat().st_size > 1024:
        console.step("Using cached Demucs vocal & ambient stems")
        return vocals_cache, ambient_cache

    v_out, a_out = _run_demucs_stems(audio_path, vocals_cache, ambient_cache, device=device)
    if v_out and a_out:
        console.step("Separated vocals + accompaniment with Demucs")
        return v_out, a_out

    if ambient_cache.exists() and ambient_cache.stat().st_size > 1024:
        return audio_path, ambient_cache

    hpss_out = _isolate_hpss(audio_path, ambient_cache, sr=SR)
    if hpss_out and hpss_out.exists():
        console.step("Extracted ambient stem with HPSS fallback")
        return audio_path, hpss_out

    return audio_path, None


def _isolate_ambient(audio_path: Path, out: Path, sr: int = SR, device: str = "cpu") -> Path | None:
    """Prefer Demucs accompaniment; fall back to librosa HPSS."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cached = audio_path.with_name(f"{audio_path.stem}_no_vocals.wav")
    if cached.exists() and cached.stat().st_size > 1024:
        shutil.copy2(cached, out)
        console.step("Using cached Demucs accompaniment")
        return out
    if _run_demucs(audio_path, cached, device=device):
        shutil.copy2(cached, out)
        console.step("Separated accompaniment with Demucs")
        return out
    return _isolate_hpss(audio_path, out, sr)


def duck_ambient(
    dub_vocals: np.ndarray,
    ambient: np.ndarray,
    sr: int = SR,
    active_gain: float = AUDIO_DEFAULT_AMBIENT_GAIN,
    idle_gain: float = AUDIO_AMBIENT_IDLE_GAIN,
    smooth_ms: int = AUDIO_DUCK_SMOOTH_MS,
) -> np.ndarray:
    """Apply speech-aware sidechain ducking to the ambient track.

    Attenuates background audio to `active_gain` while dubbed speech is active,
    and smoothly swells back up to `idle_gain` during silent pauses.
    """
    n = min(len(dub_vocals), len(ambient))
    if n == 0:
        return ambient[:0].astype(np.float32)

    voc = dub_vocals[:n].astype(np.float32)
    amb = ambient[:n].astype(np.float32)

    win = max(int(sr * smooth_ms / 1000), 1)
    # Frame-level RMS -> linear interpolation gives smooth, click-free ducking
    n_frames = max(n // win, 1)
    trimmed = voc[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1))
    # Anything above ~ -38 dBFS counts as active speech
    speech_activity = np.clip((frame_rms - 0.008) / 0.04, 0.0, 1.0)
    # Simple 1-tap temporal smoothing so pauses swell naturally
    for idx in range(1, len(speech_activity)):
        alpha = 0.45 if speech_activity[idx] > speech_activity[idx - 1] else 0.15
        speech_activity[idx] = alpha * speech_activity[idx] + (1.0 - alpha) * speech_activity[idx - 1]

    centers = (np.arange(n_frames) + 0.5) * win
    gain_env = idle_gain - (idle_gain - active_gain) * np.interp(np.arange(n), centers, speech_activity)
    return (amb * gain_env.astype(np.float32)).astype(np.float32)


def finalize_audio(
    dubbed: Path,
    original: Path,
    output: Path,
    match_loudness: bool = True,
    mix_ambient: bool = False,
    ambient_gain: float = AUDIO_DEFAULT_AMBIENT_GAIN,
    ambient_path: Path | None = None,
    device: str = "cpu",
) -> Path:
    """Apply loudness normalisation and optional speech-ducked background mixing."""
    if not match_loudness and not mix_ambient:
        if dubbed != output:
            shutil.copy2(dubbed, output)
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    work = dubbed

    if match_loudness:
        target = max(_loudness(original), AUDIO_LOUDNESS_CEIL)
        tmp = output.with_name(output.name + ".loud.wav")
        af = f"loudnorm=I={target:.1f}:{AUDIO_LOUDNESS_TARGET}"
        measured = _loudnorm_json(work)
        if measured:
            # Two-pass: feed measured values back so the normalizer doesn't re-guess
            af += (
                f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                f"offset={measured.get('target_offset', 0)}"
            )
        subprocess.run(
            [
                _FFMPEG,
                "-y",
                "-i",
                str(work),
                "-af",
                af,
                "-ar",
                str(SR),
                "-ac",
                "1",
                str(tmp),
            ],
            capture_output=True,
            check=True,
        )
        work = tmp

    if mix_ambient:
        bg = (
            ambient_path
            if (ambient_path and ambient_path.exists())
            else _isolate_ambient(original, output.with_name("ambient.wav"), sr=SR, device=device)
        )
        if bg and bg.exists():
            dub_arr = _load_raw(work, SR)
            amb_arr = _load_raw(bg, SR)
            if len(amb_arr) < len(dub_arr):
                amb_arr = np.pad(amb_arr, (0, len(dub_arr) - len(amb_arr)))
            ducked = duck_ambient(
                dub_arr,
                amb_arr[: len(dub_arr)],
                sr=SR,
                active_gain=ambient_gain,
                idle_gain=max(AUDIO_AMBIENT_IDLE_GAIN, ambient_gain),
            )
            mixed = dub_arr + ducked
            pk = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
            if pk > 0.99:
                mixed = mixed * (0.99 / pk)
            tmp = output.with_name(output.name + ".amb.wav")
            sf.write(str(tmp), mixed.astype(np.float32), SR)
            work = tmp

    if work != output:
        shutil.move(str(work), str(output))
    for s in (".loud.wav", ".amb.wav"):
        p = output.with_name(output.name + s)
        if p.exists() and p != output:
            p.unlink()
    return output


# ── Video muxing ────────────────────────────────────────────────────────


def render_video(
    video_path: Path,
    subtitle_path: Path | None,
    dub_audio_path: Path | None,
    output_path: Path,
):
    output_path = _confine(output_path)
    cmd = [_FFMPEG, "-y", "-i", str(video_path)]
    if dub_audio_path:
        cmd.extend(["-i", str(dub_audio_path)])
    vf = []
    if subtitle_path:
        sp = str(subtitle_path.resolve()).replace("\\", "/").replace(":", "\\:")
        vf.append(f"subtitles='{sp}'")
    if vf:
        cmd.extend(["-vf", ",".join(vf), "-c:v", FFMPEG_VIDEO_CODEC])
    else:
        # Nothing burned in: stream-copy instead of a full re-encode
        cmd.extend(["-c:v", FFMPEG_MUX_VIDEO_CODEC])
    if dub_audio_path:
        cmd.extend(["-c:a", FFMPEG_AUDIO_CODEC, "-map", "0:v:0", "-map", "1:a:0"])
    else:
        cmd.extend(["-c:a", "copy"])
    cmd.append(str(output_path))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {res.stderr[-500:]}")
