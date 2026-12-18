"""Closed-loop Isochrony Critic — measures actual TTS duration and rewrites timing outliers."""

import asyncio
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Awaitable, Callable, List, Optional

import soundfile as sf

from youtube_auto_dub import events
from youtube_auto_dub.settings import (
    CRITIC_MAX_PASSES,
    CRITIC_MAX_RATIO,
    CRITIC_MIN_RATIO,
    SPEECH_BUDGET_SLACK,
    SPEECH_CHARS_PER_SEC,
    TEMPO_GAP_MS,
    SubtitleSegment,
)

log = logging.getLogger(__name__)


@dataclass
class TimingOutlier:
    index: int
    actual_s: float
    target_s: float
    ratio: float
    direction: str  # "shorten" | "expand"


@dataclass
class CriticStats:
    checked: int = 0
    outliers_initial: int = 0
    rewritten: int = 0
    improved: int = 0
    outliers_final: int = 0
    mean_abs_err_before: float = 0.0
    mean_abs_err_after: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_slot_budgets(segments: List[SubtitleSegment], source_duration: float, gap_ms: int = TEMPO_GAP_MS) -> List[float]:
    """Available time window per segment (matching audio_processing.align_segments)."""
    n = len(segments)
    budgets: List[float] = []
    for i, seg in enumerate(segments):
        is_last = i + 1 >= n
        if not is_last:
            slot = segments[i + 1].start - seg.start - gap_ms / 1000.0
        else:
            slot = source_duration - seg.start
        budgets.append(max(slot, seg.duration, 0.25))
    return budgets


def _wav_duration(path: Optional[Path]) -> float:
    if not path or not path.exists():
        return 0.0
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


def find_timing_outliers(
    segments: List[SubtitleSegment],
    wav_durations: List[float],
    slot_budgets: List[float],
    min_ratio: float = CRITIC_MIN_RATIO,
    max_ratio: float = CRITIC_MAX_RATIO,
) -> List[TimingOutlier]:
    """Identify synthesized segments whose actual spoken ratio falls outside [min_ratio, max_ratio]."""
    outliers: List[TimingOutlier] = []
    for idx, (seg, actual_s, target_s) in enumerate(zip(segments, wav_durations, slot_budgets)):
        if actual_s <= 0 or target_s <= 0 or not (seg.translated_text_dub or "").strip():
            continue
        ratio = actual_s / target_s
        if ratio > max_ratio:
            outliers.append(TimingOutlier(idx, actual_s, target_s, ratio, "shorten"))
        elif ratio < min_ratio:
            outliers.append(TimingOutlier(idx, actual_s, target_s, ratio, "expand"))
    return outliers


def _mean_abs_ratio_err(wav_durations: List[float], slot_budgets: List[float]) -> float:
    errs = [abs((d / b) - 1.0) for d, b in zip(wav_durations, slot_budgets) if d > 0 and b > 0]
    return round(sum(errs) / len(errs), 4) if errs else 0.0


async def run_isochrony_critic(
    segments: List[SubtitleSegment],
    source_duration: float,
    llm_client,
    brief: dict,
    target_lang: str,
    synth_fn: Callable[[int, SubtitleSegment], Awaitable[Optional[Path]]],
    max_passes: int = CRITIC_MAX_PASSES,
    min_ratio: float = CRITIC_MIN_RATIO,
    max_ratio: float = CRITIC_MAX_RATIO,
    batch_size: int = 12,
) -> CriticStats:
    """Iteratively paraphrase & re-synthesize timing outliers until ratio stabilizes near 1.0."""
    budgets = compute_slot_budgets(segments, source_duration)
    durations = [_wav_duration(seg.tts_audio_path) for seg in segments]
    checked = sum(1 for d in durations if d > 0)

    initial_outliers = find_timing_outliers(segments, durations, budgets, min_ratio=min_ratio, max_ratio=max_ratio)
    stats = CriticStats(
        checked=checked,
        outliers_initial=len(initial_outliers),
        mean_abs_err_before=_mean_abs_ratio_err(durations, budgets),
    )

    if not initial_outliers or llm_client is None:
        stats.outliers_final = len(initial_outliers)
        stats.mean_abs_err_after = stats.mean_abs_err_before
        return stats

    cps = SPEECH_CHARS_PER_SEC.get((target_lang or "en").lower(), SPEECH_CHARS_PER_SEC["en"])

    for _pass in range(max_passes):
        outliers = find_timing_outliers(segments, durations, budgets, min_ratio=min_ratio, max_ratio=max_ratio)
        if not outliers:
            break

        for i in range(0, len(outliers), batch_size):
            batch = outliers[i : i + batch_size]
            payload = [
                {
                    "id": o.index,
                    "source_text": segments[o.index].source_text,
                    "current_text": segments[o.index].translated_text_dub,
                    "actual_s": round(o.actual_s, 2),
                    "target_s": round(o.target_s, 2),
                    "target_chars": max(8, int(o.target_s * cps * SPEECH_BUDGET_SLACK)),
                    "direction": o.direction,
                }
                for o in batch
            ]
            try:
                rewrites = await llm_client.rewrite_for_timing(payload, brief, target_lang)
            except Exception as exc:
                log.warning("Critic rewrite batch failed: %s", exc)
                continue

            async def _resynth_one(outlier: TimingOutlier, new_text: str) -> None:
                seg = segments[outlier.index]
                old_text = seg.translated_text_dub
                old_path = seg.tts_audio_path
                old_dur = durations[outlier.index]
                old_err = abs((old_dur / outlier.target_s) - 1.0)

                cleaned = (new_text or "").strip()
                if not cleaned or cleaned == old_text:
                    return

                stats.rewritten += 1
                seg.translated_text_dub = cleaned
                try:
                    new_path = await synth_fn(outlier.index, seg)
                except Exception as exc:
                    log.debug("Critic re-synth failed seg %d: %s", outlier.index, exc)
                    new_path = None

                new_dur = _wav_duration(new_path)
                new_err = abs((new_dur / outlier.target_s) - 1.0) if new_dur > 0 else float("inf")

                # Monotonic safety: keep rewritten audio ONLY if closer to 1.0x slot timing
                if new_path and new_dur > 0 and new_err < old_err:
                    seg.tts_audio_path = new_path
                    durations[outlier.index] = new_dur
                    stats.improved += 1
                    events.emit(
                        "critic",
                        "progress",
                        detail=f"seg {outlier.index}: {outlier.ratio:.2f}x -> {new_dur / outlier.target_s:.2f}x",
                        segment=outlier.index,
                        before_ratio=round(outlier.ratio, 2),
                        after_ratio=round(new_dur / outlier.target_s, 2),
                    )
                else:
                    seg.translated_text_dub = old_text
                    seg.tts_audio_path = old_path

            await asyncio.gather(*[_resynth_one(o, txt) for o, txt in zip(batch, rewrites)])

    final_outliers = find_timing_outliers(segments, durations, budgets, min_ratio=min_ratio, max_ratio=max_ratio)
    stats.outliers_final = len(final_outliers)
    stats.mean_abs_err_after = _mean_abs_ratio_err(durations, budgets)
    return stats
