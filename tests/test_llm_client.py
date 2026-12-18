"""Tests for multi-backend LLM client (Gemini / Groq / Ollama) without live network."""

from unittest.mock import AsyncMock

import httpx
import pytest

from youtube_auto_dub.llm_client import LLMClient, LLMTranslationError, _extract_json
from youtube_auto_dub.settings import SubtitleSegment, VideoMetadata


def test_extract_json_handles_markdown_fences():
    raw = '```json\n{"topic": "AI", "glossary": {"LLM": "LLM"}}\n```'
    parsed = _extract_json(raw)
    assert parsed["topic"] == "AI"
    assert parsed["glossary"]["LLM"] == "LLM"


@pytest.mark.asyncio
async def test_detect_backend_priority(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    async with LLMClient("auto") as client:
        assert await client.detect_backend() == "gemini"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    async with LLMClient("auto") as client:
        assert await client.detect_backend() == "xai"

    monkeypatch.delenv("XAI_API_KEY", raising=False)
    async with LLMClient("auto") as client:
        assert await client.detect_backend() == "groq"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    async with LLMClient("auto") as client:
        client.client.get = AsyncMock(
            return_value=httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        )
        assert await client.detect_backend() == "ollama"
        assert client.ollama_model == "qwen2.5:7b"


@pytest.mark.asyncio
async def test_detect_backend_returns_none_when_nothing_available(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    async with LLMClient("auto") as client:
        client.client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        assert await client.detect_backend() is None


def test_load_dotenv_sets_missing_env_vars(monkeypatch, tmp_path):
    from youtube_auto_dub.settings import _load_dotenv

    monkeypatch.delenv("YAD_TEST_DOTENV_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nYAD_TEST_DOTENV_KEY="hello"\n', encoding="utf-8")
    _load_dotenv(env_file)
    import os

    assert os.environ.get("YAD_TEST_DOTENV_KEY") == "hello"


@pytest.mark.asyncio
async def test_build_translation_brief_returns_parsed_brief(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    async with LLMClient("groq") as client:
        client.complete_json = AsyncMock(
            return_value={
                "topic": "PyTorch kernels",
                "tone": "energetic technical tutorial",
                "glossary": {"kernel": "kernel"},
            }
        )
        brief = await client.build_translation_brief(
            VideoMetadata(title="CUDA Kernels 101"), ["Let's write a kernel"], "en", "es"
        )
        assert brief["topic"] == "PyTorch kernels"
        assert brief["glossary"]["kernel"] == "kernel"


@pytest.mark.asyncio
async def test_translate_segments_parses_translations(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    segs = [
        SubtitleSegment(start=0.0, end=2.0, source_text="Hello world", speaker=0),
        SubtitleSegment(start=2.0, end=4.0, source_text="Welcome back", speaker=0),
    ]
    async with LLMClient("groq") as client:
        client.complete_json = AsyncMock(return_value={"translations": ["Hola mundo", "Bienvenido de nuevo"]})
        out = await client.translate_segments(segs, {"topic": "intro", "tone": "casual", "glossary": {}}, "en", "es")
        assert out == ["Hola mundo", "Bienvenido de nuevo"]


@pytest.mark.asyncio
async def test_translate_segments_raises_on_length_mismatch(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    segs = [
        SubtitleSegment(start=0.0, end=2.0, source_text="Hello world", speaker=0),
        SubtitleSegment(start=2.0, end=4.0, source_text="Welcome back", speaker=0),
    ]
    async with LLMClient("groq") as client:
        client.complete_json = AsyncMock(return_value={"translations": ["Only one"]})
        with pytest.raises(LLMTranslationError):
            await client.translate_segments(segs, {}, "en", "es")


@pytest.mark.asyncio
async def test_rewrite_for_timing_returns_rewrites(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    items = [
        {
            "id": 0,
            "source_text": "We need to optimize this quickly.",
            "current_text": "Necesitamos optimizar este código muy rápidamente ahora mismo.",
            "actual_s": 4.2,
            "target_s": 2.0,
            "target_chars": 26,
            "direction": "shorten",
        }
    ]
    async with LLMClient("gemini") as client:
        client.complete_json = AsyncMock(return_value={"rewrites": ["Optimicemos esto rápido."]})
        out = await client.rewrite_for_timing(items, {"tone": "concise"}, "es")
        assert out == ["Optimicemos esto rápido."]
