"""Tests for voice lookup functions (no network calls)."""

import pytest

from youtube_auto_dub.speech_synthesis import pick_voice, tts_cache_key


class TestPickVoice:
    def test_returns_string(self):
        voice = pick_voice("en", gender="female")
        assert isinstance(voice, str)
        assert len(voice) > 0

    def test_male(self):
        voice = pick_voice("en", gender="male")
        assert isinstance(voice, str)

    def test_fallback_gender(self):
        voice = pick_voice("am", gender="male")
        assert isinstance(voice, str)

    def test_unknown_language(self):
        with pytest.raises(ValueError, match="not found|not in map"):
            pick_voice("zz", gender="female")


class TestTtsCacheKey:
    def test_deterministic_and_sensitive_to_inputs(self):
        k1 = tts_cache_key("edge", "en-US-AriaNeural", "", "hello")
        assert k1 == tts_cache_key("edge", "en-US-AriaNeural", "", "hello")
        assert k1.endswith(".wav")
        assert k1 != tts_cache_key("edge", "en-US-JennyNeural", "", "hello")  # voice
        assert k1 != tts_cache_key("edge", "en-US-AriaNeural", "", "world")  # text
        assert k1 != tts_cache_key("qwen", "en-US-AriaNeural", "", "hello")  # engine
        assert k1 != tts_cache_key("edge", "en-US-AriaNeural", "s.mp3", "hello")  # sample
