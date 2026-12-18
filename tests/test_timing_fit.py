from youtube_auto_dub.settings import SubtitleSegment
from youtube_auto_dub.timing_fit import fit_dub_segments, fit_text, speech_char_budget


class TestSpeechCharBudget:
    def test_scales_with_duration(self):
        assert speech_char_budget(2.0, "en") > speech_char_budget(1.0, "en")

    def test_cjk_is_tighter_than_english(self):
        assert speech_char_budget(3.0, "zh") < speech_char_budget(3.0, "en")

    def test_unknown_lang_uses_english_rate(self):
        assert speech_char_budget(2.0, "xx") == speech_char_budget(2.0, "en")

    def test_floor(self):
        assert speech_char_budget(0.0, "en") == 8


class TestFitText:
    def test_short_text_unchanged(self):
        assert fit_text("hello", 20) == "hello"

    def test_cuts_at_sentence(self):
        text = "First sentence. Second sentence that is very long."
        out = fit_text(text, 16)
        assert out == "First sentence"

    def test_cuts_at_words_when_no_clause(self):
        assert fit_text("one two three four", 9) == "one two"

    def test_hard_truncates_unspaced(self):
        assert fit_text("abcdefghij", 4) == "abcd"


class TestFitDubSegments:
    def test_shortens_overlong_dub_line(self):
        seg = SubtitleSegment(
            start=0.0,
            end=1.0,
            source_text="x",
            translated_text_dub="This line is far too long for a one second slot and must be cut.",
        )
        n = fit_dub_segments([seg], "en")
        assert n == 1
        assert len(seg.translated_text_dub) < 64
        assert len(seg.translated_text_dub) <= speech_char_budget(1.0, "en")
