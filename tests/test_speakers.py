from youtube_auto_dub.settings import SubtitleSegment
from youtube_auto_dub.speakers import pick_speaker_windows


class TestPickSpeakerWindows:
    def test_picks_longest_clip_per_speaker(self):
        segs = [
            SubtitleSegment(start=0.0, end=2.5, source_text="a", speaker=0),
            SubtitleSegment(start=3.0, end=12.0, source_text="b", speaker=0),
            SubtitleSegment(start=12.0, end=14.5, source_text="c", speaker=1),
        ]
        windows = pick_speaker_windows(segs, min_dur=2.0, max_dur=15.0)
        assert windows[0] == (3.0, 12.0)
        assert windows[1] == (12.0, 14.5)

    def test_caps_max_duration(self):
        segs = [SubtitleSegment(start=1.0, end=30.0, source_text="a", speaker=0)]
        windows = pick_speaker_windows(segs, min_dur=2.0, max_dur=15.0)
        assert windows[0] == (1.0, 16.0)

    def test_skips_short_speakers(self):
        segs = [SubtitleSegment(start=0.0, end=0.4, source_text="a", speaker=0)]
        assert pick_speaker_windows(segs, min_dur=2.0) == {}

    def test_none_speaker_is_zero(self):
        segs = [SubtitleSegment(start=0.0, end=5.0, source_text="a", speaker=None)]
        assert 0 in pick_speaker_windows(segs)
