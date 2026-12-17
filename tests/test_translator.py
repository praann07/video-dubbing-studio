"""Tests for the GoogleTranslator class (no network calls)."""

import json

import pytest

from youtube_auto_dub.translator import BATCH_CHUNK, GoogleTranslator


class _Resp:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text


class _RpcClient:
    """Fake httpx client: token page + a 200 RPC response with valid payload."""

    async def get(self, *args, **kwargs):
        return _Resp(200, "no token here")

    async def post(self, *args, **kwargs):
        parts = [["Hello world"], ["Second line"]]
        data = ["x", [[[None, None, None, None, None, parts]]]]
        inner = json.dumps(data).replace("\\", "\\\\").replace('"', '\\"')
        return _Resp(200, f'["wrb.fr","MkEWBc","{inner}",null,null,null,"generic"]')

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_source_equals_target_skips_translation():
    """When source == target, translate() should return the text unchanged."""
    translator = GoogleTranslator()
    text = "This is a test sentence."
    result = await translator.translate(text, source="en", target="en")
    assert result == text
    await translator.close()


@pytest.mark.asyncio
async def test_empty_text_returns_empty():
    translator = GoogleTranslator()
    assert await translator.translate("", source="en", target="vi") == ""
    await translator.close()


@pytest.mark.asyncio
async def test_batch_source_equals_target():
    translator = GoogleTranslator()
    texts = ["Hello", "World", "Test"]
    result = await translator.translate_batch(texts, source="en", target="en")
    assert result == texts
    await translator.close()


@pytest.mark.asyncio
async def test_rpc_response_is_parsed_text_not_coroutine():
    """Regression: _translate_rpc must await _parse_rpc_response."""
    translator = GoogleTranslator()
    translator.client = _RpcClient()
    result = await translator._translate_rpc("hi", "en", "vi")
    assert isinstance(result, str)
    assert result == "Hello world Second line"
    await translator.close()


@pytest.mark.asyncio
async def test_translate_raises_when_all_methods_fail(monkeypatch):
    """Returning input here would render an untranslated video as success."""
    monkeypatch.setattr("youtube_auto_dub.translator.TRANSLATE_RETRIES", 1)
    monkeypatch.setattr("youtube_auto_dub.translator.TRANSLATE_RETRY_DELAY", 0)
    translator = GoogleTranslator()

    async def boom(*args, **kwargs):
        raise RuntimeError("boom")

    translator._translate_rpc = boom
    translator._translate_scrape = boom
    with pytest.raises(RuntimeError, match="Translation failed"):
        await translator.translate("hello", source="en", target="vi")
    await translator.close()


@pytest.mark.asyncio
async def test_batch_is_chunked_for_get_fallback():
    """Whole-video batches exceed URL limits (HTTP 400) on the scrape path."""
    translator = GoogleTranslator()
    sizes = []

    async def fake(text, source="auto", target="vi"):
        n = text.count("|||") + 1
        sizes.append(n)
        return "\n\n|||\n\n".join(["x"] * n)

    translator.translate = fake
    texts = [f"seg {i}" for i in range(BATCH_CHUNK * 2 + 5)]
    out = await translator.translate_batch(texts, target="vi")
    assert out == ["x"] * len(texts)
    assert max(sizes) <= BATCH_CHUNK
    await translator.close()


@pytest.mark.asyncio
async def test_rpc_f_req_uses_batched_envelope():
    """Google's batchexecute expects f.req = [[["MkEWBc", arg, null, "generic"]]].

    A single-level nesting gets HTTP 400 (caught during live end-to-end testing).
    """
    translator = GoogleTranslator()
    captured = {}

    class _Cap:
        async def post(self, *a, **kw):
            captured["data"] = kw.get("data")
            raise RuntimeError("stop after capture")

    translator.client = _Cap()
    translator.bl = "test-token"
    with pytest.raises(Exception):
        await translator._translate_rpc("hi", "en", "de")

    f_req = json.loads(captured["data"]["f.req"])
    assert f_req[0][0][0] == "MkEWBc"


@pytest.mark.asyncio
async def test_translator_async_context_manager():
    async with GoogleTranslator() as translator:
        assert isinstance(translator, GoogleTranslator)


def test_typed_errors_subclass_runtime_error():
    from youtube_auto_dub.translator import RateLimitError, TranslationError

    assert issubclass(TranslationError, RuntimeError)
    assert issubclass(RateLimitError, TranslationError)


@pytest.mark.asyncio
async def test_translate_retries_transient_errors(monkeypatch):
    """Transient failures are retried before falling through to the next method."""
    monkeypatch.setattr("youtube_auto_dub.translator.TRANSLATE_RETRY_DELAY", 0)
    translator = GoogleTranslator()
    calls = {"n": 0}

    async def flaky(text, source, target):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429")
        return "ok"

    translator._translate_rpc = flaky
    result = await translator.translate("hello", source="en", target="vi")
    assert result == "ok"
    assert calls["n"] == 3
    await translator.close()
