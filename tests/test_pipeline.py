"""Tests for the pipeline's pure helper functions (no network, no models)."""

from types import SimpleNamespace

from youtube_auto_dub.pipeline import (
    _resolve_voices,
    _translation_cache_key,
    _translation_plan,
    apply_quality_preset,
)
from youtube_auto_dub.settings import SubtitleSegment


class TestTranslationPlan:
    def test_source_equals_target_skips_both(self):
        plan = _translation_plan("both", "en", "en", "en")
        assert plan["sub_same"] and plan["dub_same"]
        assert not plan["need_sub"] and not plan["need_dub"]

    def test_sub_and_dub_same_lang_reuses_sub(self):
        plan = _translation_plan("both", "en", "es", "es")
        assert plan["dub_reuses_sub"]
        assert plan["need_sub"]
        assert not plan["need_dub"], "dub must reuse the sub translation, not re-translate"

    def test_distinct_sub_and_dub_langs_both_needed(self):
        plan = _translation_plan("both", "en", "es", "fr")
        assert plan["need_sub"] and plan["need_dub"]
        assert not plan["dub_reuses_sub"]

    def test_sub_only_mode(self):
        plan = _translation_plan("sub", "en", "es", "fr")
        assert plan["need_sub"]
        assert not plan["need_dub"]

    def test_dub_only_mode(self):
        plan = _translation_plan("dub", "en", "es", "fr")
        assert plan["need_dub"]
        assert not plan["need_sub"]

    def test_unknown_source_lang_never_marks_same(self):
        # lang_detected is None (auto-detect failed) → nothing is "same", translate everything
        plan = _translation_plan("both", None, "en", "en")
        assert not plan["sub_same"] and not plan["dub_same"]
        assert plan["need_sub"]


class TestTranslationCacheKey:
    def test_deterministic(self):
        k1 = _translation_cache_key("base", "en", ["a", "b"], "vi")
        k2 = _translation_cache_key("base", "en", ["a", "b"], "vi")
        assert k1 == k2

    def test_sensitive_to_each_input(self):
        base = _translation_cache_key("base", "en", ["a"], "vi")
        assert base != _translation_cache_key("small", "en", ["a"], "vi")  # model
        assert base != _translation_cache_key("base", "de", ["a"], "vi")  # detected lang
        assert base != _translation_cache_key("base", "en", ["b"], "vi")  # source text
        assert base != _translation_cache_key("base", "en", ["a"], "fr")  # target

    def test_key_shape(self):
        key = _translation_cache_key("base", "en", ["a"], "vi")
        assert key.startswith("trans_base_en_")
        assert key.endswith("_vi")


class TestResolveVoices:
    def _segs(self):
        return [
            SubtitleSegment(start=0.0, end=1.0, source_text="a", speaker=0),
            SubtitleSegment(start=1.0, end=2.0, source_text="b", speaker=1),
        ]

    def test_diarize_edge_returns_per_speaker_map(self):
        spk_map, base = _resolve_voices(no_diarize=False, tts_engine="edge", segments=self._segs(), dub_lang="en", gender="female")
        assert base is None
        assert set(spk_map.keys()) == {0, 1}
        assert all(isinstance(v, str) and v for v in spk_map.values())

    def test_no_diarize_edge_returns_single_base_voice(self):
        spk_map, base = _resolve_voices(no_diarize=True, tts_engine="edge", segments=self._segs(), dub_lang="en", gender="female")
        assert spk_map == {}
        assert isinstance(base, str) and base

    def test_qwen_has_no_base_voice(self):
        # Regression: qwen previously left base_voice unbound → NameError in synth()
        spk_map, base = _resolve_voices(no_diarize=True, tts_engine="qwen", segments=self._segs(), dub_lang="en", gender="female")
        assert spk_map == {}
        assert base is None

    def test_qwen_with_diarize_still_no_edge_map(self):
        spk_map, base = _resolve_voices(no_diarize=False, tts_engine="qwen", segments=self._segs(), dub_lang="en", gender="female")
        assert spk_map == {}
        assert base is None


class TestApplyQualityPreset:
    def _args(self, **over):
        ns = SimpleNamespace(
            quality="fast",
            whisper_model=None,
            preserve_bg=False,
            tts_engine="edge",
            auto_clone=False,
        )
        for k, v in over.items():
            setattr(ns, k, v)
        return ns

    def test_fast_is_noop(self):
        args = self._args()
        apply_quality_preset(args, cuda=True)
        assert args.whisper_model is None
        assert args.preserve_bg is False
        assert args.auto_clone is False

    def test_studio_cpu_sets_small_and_bg(self):
        args = self._args(quality="studio")
        apply_quality_preset(args, cuda=False)
        assert args.whisper_model == "small"
        assert args.preserve_bg is True
        assert args.auto_clone is False

    def test_studio_cuda_sets_medium(self):
        args = self._args(quality="studio")
        apply_quality_preset(args, cuda=True)
        assert args.whisper_model == "medium"

    def test_studio_keeps_explicit_whisper(self):
        args = self._args(quality="studio", whisper_model="tiny")
        apply_quality_preset(args, cuda=True)
        assert args.whisper_model == "tiny"

    def test_studio_qwen_enables_clone(self):
        args = self._args(quality="studio", tts_engine="qwen")
        apply_quality_preset(args, cuda=False)
        assert args.auto_clone is True


class TestTranslateCachedFallback:
    def test_translate_cached_falls_back_to_google_when_llm_fails(self, monkeypatch, tmp_path):
        import asyncio

        import youtube_auto_dub.pipeline as pipe

        class FakeProject:
            segments = [SubtitleSegment(start=0.0, end=2.0, source_text="Hello")]
            metadata = None

            def load_cache(self, key):
                return None

            def save_cache(self, key, data):
                pass

        class FailingLLM:
            async def detect_backend(self):
                return "ollama"

            async def build_translation_brief(self, *a, **k):
                return {}

            async def translate_segments(self, *a, **k):
                raise RuntimeError("boom")

        class FakeGoogle:
            async def translate_batch(self, texts, source="auto", target="es"):
                return ["Hola"]

            async def close(self):
                pass

        monkeypatch.setattr(pipe, "GoogleTranslator", FakeGoogle)
        out = asyncio.run(
            pipe._translate_cached(
                FakeProject(),
                ["Hello"],
                "base",
                "en",
                None,
                "es",
                llm_client=FailingLLM(),
            )
        )
        assert out == ["Hola"]


class TestReportCriticStats:
    def test_report_writes_critic_stats(self, monkeypatch, tmp_path):
        import json

        import youtube_auto_dub.report as rep

        monkeypatch.setattr(rep, "REPORTS_DIR", tmp_path)
        out_mp4 = tmp_path / "out.mp4"
        out_mp4.write_bytes(b"mp4")
        critic = {"checked": 5, "outliers_initial": 2, "rewritten": 2, "improved": 2, "outliers_final": 0}
        jpath = rep.write(
            video_id="vid123",
            url="https://youtube.com/watch?v=vid123",
            mode="both",
            sub_lang="es",
            dub_lang="es",
            source_lang="en",
            stages=[("Download", 1.0)],
            n_segments=5,
            n_speakers=1,
            output_path=out_mp4,
            run_id="vid123_1",
            critic_stats=critic,
        )
        data = json.loads(jpath.read_text(encoding="utf-8"))
        assert data["critic"]["improved"] == 2
        md_text = (tmp_path / "vid123.md").read_text(encoding="utf-8")
        assert "Isochrony Critic" in md_text
