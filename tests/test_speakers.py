from youtube_auto_dub.settings import SubtitleSegment
from youtube_auto_dub.speakers import estimate_speaker_gender, pick_speaker_windows, speaker_voices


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


class TestGenderEstimation:
    def test_estimate_speaker_gender_separates_low_and_high_pitch(self, tmp_path):
        import numpy as np
        import soundfile as sf

        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        male_clip = 0.4 * np.sin(2 * np.pi * 115.0 * t)
        female_clip = 0.4 * np.sin(2 * np.pi * 215.0 * t)
        wav = tmp_path / "dialog.wav"
        sf.write(str(wav), np.concatenate([male_clip, female_clip]), sr)

        segs = [
            SubtitleSegment(start=0.0, end=1.0, source_text="hi", speaker=0),
            SubtitleSegment(start=1.0, end=2.0, source_text="hello", speaker=1),
        ]
        genders = estimate_speaker_gender(wav, segs)
        assert genders[0] == "male"
        assert genders[1] == "female"

    def test_speaker_voices_respects_speaker_genders(self):
        from youtube_auto_dub.speakers import _load_lang_map

        segs = [
            SubtitleSegment(start=0.0, end=1.0, source_text="hi", speaker=0),
            SubtitleSegment(start=1.0, end=2.0, source_text="hello", speaker=1),
        ]
        data = _load_lang_map()
        vmap = speaker_voices(segs, "en", gender="female", speaker_genders={0: "male", 1: "female"})
        assert vmap[0] in data["en"]["voices"]["male"]
        assert vmap[1] in data["en"]["voices"]["female"]
        assert vmap[0] != vmap[1]
