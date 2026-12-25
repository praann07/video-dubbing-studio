"""Additional TTS backends — ElevenLabs, OpenAI TTS, and a unified interface."""

import asyncio
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

# ── ElevenLabs TTS ─────────────────────────────────────────────────────────


async def speak_elevenlabs(
    text: str,
    voice: str,
    dest: Path,
    *,
    api_key: str | None = None,
    model: str = "eleven_flash_v2_5",
    stability: float = 0.35,
    similarity_boost: float = 0.85,
) -> Path:
    """Synthesize speech via ElevenLabs API.

    Requires ``ELEVENLABS_API_KEY`` env var or explicit ``api_key``.
    Install: ``pip install elevenlabs``

    Returns the path to the saved WAV file.
    """
    api_key = api_key or os.environ.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        raise ValueError("ElevenLabs API key required — set ELEVENLABS_API_KEY")

    try:
        from elevenlabs import VoiceSettings
        from elevenlabs.client import ElevenLabs

        client = ElevenLabs(api_key=api_key)
    except ImportError:
        raise ImportError("elevenlabs not installed — run: pip install elevenlabs") from None

    loop = asyncio.get_event_loop()

    def _sync() -> bytes:
        audio = client.text_to_speech.convert(
            text=text,
            voice_id=voice,
            model_id=model,
            output_format="pcm_16000",
            voice_settings=VoiceSettings(
                stability=stability,
                similarity_boost=similarity_boost,
            ),
        )
        return b"".join(audio) if hasattr(audio, "__iter__") else audio  # type: ignore[union-attr]

    try:
        audio_bytes = await loop.run_in_executor(None, _sync)
    except Exception as exc:
        log.warning("ElevenLabs TTS failed: %s", exc)
        raise

    import numpy as np
    import soundfile as sf

    arr: np.ndarray = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    sf.write(str(dest), arr, 16000)
    return dest


# ── OpenAI TTS ─────────────────────────────────────────────────────────────


async def speak_openai(
    text: str,
    dest: Path,
    *,
    api_key: str | None = None,
    model: str = "tts-1",
    voice: str = "alloy",
    speed: float = 1.0,
) -> Path:
    """Synthesize speech via OpenAI TTS API.

    Requires ``OPENAI_API_KEY`` env var or explicit ``api_key``.
    Returns the path to the saved WAV file.
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("OpenAI API key required — set OPENAI_API_KEY")

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key)
    except ImportError:
        raise ImportError("openai not installed — run: pip install openai") from None

    try:
        response = await client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            speed=speed,
            response_format="wav",
        )
        audio_bytes = response.content
    except Exception as exc:
        log.warning("OpenAI TTS failed: %s", exc)
        raise

    import numpy as np
    import soundfile as sf

    arr: np.ndarray = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    sf.write(str(dest), arr, 24000)
    return dest


# ── Unified dispatch ───────────────────────────────────────────────────────


async def speak_with_backend(
    text: str,
    dest: Path,
    backend: str,
    *,
    voice: str = "",
    language: str = "en",
    **kwargs,
) -> Path:
    """Dispatch TTS to the selected backend.

    Supported backends: ``edge``, ``qwen``, ``elevenlabs``, ``openai``.
    """
    if backend == "edge":
        from youtube_auto_dub.speech_synthesis import speak_edge

        return await speak_edge(text, voice or "en-US-AriaNeural", dest)
    elif backend == "qwen":
        from youtube_auto_dub.speech_synthesis import speak_qwen

        return await speak_qwen(text, dest, language=language, **kwargs)
    elif backend == "elevenlabs":
        return await speak_elevenlabs(text, voice or "21m00Tcm4TlvDq8ikWAM", dest, **kwargs)
    elif backend == "openai":
        return await speak_openai(text, dest, voice=voice or "alloy", **kwargs)
    else:
        raise ValueError(f"Unknown TTS backend: {backend}")
