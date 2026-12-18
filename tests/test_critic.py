"""Tests for closed-loop Isochrony Critic."""

from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
import soundfile as sf

from youtube_auto_dub.critic import find_timing_outliers, run_isochrony_critic
from youtube_auto_dub.settings import SubtitleSegment


def _write_wav(path: Path, seconds: float, sr: int = 16000) -> Path:
    sf.write(str(path), np.zeros(int(seconds * sr), dtype=np.float32), sr)
    return path


def test_find_timing_outliers_identifies_over_and_under_budget():
    segs = [
        SubtitleSegment(start=0.0, end=2.0, source_text="a", translated_text_dub="too long"),
        SubtitleSegment(start=2.0, end=4.0, source_text="b", translated_text_dub="just right"),
        SubtitleSegment(start=4.0, end=6.0, source_text="c", translated_text_dub="too short"),
    ]
    outliers = find_timing_outliers(segs, [3.2, 2.0, 1.0], [2.0, 2.0, 2.0], min_ratio=0.85, max_ratio=1.25)
    assert len(outliers) == 2
    assert outliers[0].index == 0 and outliers[0].direction == "shorten"
    assert outliers[1].index == 2 and outliers[1].direction == "expand"


@pytest.mark.asyncio
async def test_critic_keeps_improvement_monotonically(tmp_path):
    wav0 = _write_wav(tmp_path / "seg0_v1.wav", 4.0)
    wav1 = _write_wav(tmp_path / "seg1_v1.wav", 2.0)
    segs = [
        SubtitleSegment(
            start=0.0,
            end=2.0,
            source_text="Long source line",
            translated_text_dub="Very long initial dub",
            tts_audio_path=wav0,
        ),
        SubtitleSegment(start=2.0, end=4.0, source_text="Ok line", translated_text_dub="Good dub", tts_audio_path=wav1),
    ]

    llm = AsyncMock()
    llm.rewrite_for_timing = AsyncMock(return_value=["Short natural dub"])

    async def fake_synth(idx: int, seg: SubtitleSegment):
        out = tmp_path / f"seg{idx}_v2.wav"
        return _write_wav(out, 2.05)

    stats = await run_isochrony_critic(
        segs,
        source_duration=4.0,
        llm_client=llm,
        brief={"tone": "casual"},
        target_lang="en",
        synth_fn=fake_synth,
        max_passes=1,
    )
    assert segs[0].translated_text_dub == "Short natural dub"
    assert segs[0].tts_audio_path == tmp_path / "seg0_v2.wav"
    assert stats.outliers_initial == 1
    assert stats.improved == 1
    assert stats.outliers_final == 0
    assert stats.mean_abs_err_after < stats.mean_abs_err_before


@pytest.mark.asyncio
async def test_critic_rejects_worse_rewrite(tmp_path):
    wav0 = _write_wav(tmp_path / "seg0_v1.wav", 3.5)
    segs = [
        SubtitleSegment(start=0.0, end=2.0, source_text="Source", translated_text_dub="Original dub", tts_audio_path=wav0),
    ]

    llm = AsyncMock()
    llm.rewrite_for_timing = AsyncMock(return_value=["Even longer rewritten dub"])

    async def fake_synth(idx: int, seg: SubtitleSegment):
        out = tmp_path / f"seg{idx}_v2.wav"
        return _write_wav(out, 4.5)

    stats = await run_isochrony_critic(
        segs,
        source_duration=2.0,
        llm_client=llm,
        brief={},
        target_lang="en",
        synth_fn=fake_synth,
        max_passes=1,
    )
    # Must preserve the better original line and original wav
    assert segs[0].translated_text_dub == "Original dub"
    assert segs[0].tts_audio_path == wav0
    assert stats.improved == 0
    assert stats.outliers_final == 1
