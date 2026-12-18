"""Multi-backend LLM client for context-aware translation and isochrony rewriting."""

import json
import logging
import os
import re
from typing import Any, List, Optional

import httpx

from youtube_auto_dub.settings import (
    LLM_DEFAULT_BACKEND,
    LLM_GEMINI_MODEL,
    LLM_GROQ_MODEL,
    LLM_OLLAMA_MODEL,
    LLM_OLLAMA_URL,
    LLM_TIMEOUT,
    LLM_XAI_MODEL,
    SPEECH_BUDGET_SLACK,
    SPEECH_CHARS_PER_SEC,
)

log = logging.getLogger(__name__)


class LLMTranslationError(RuntimeError):
    """Raised when LLM translation/rewriting fails or returns malformed structure."""


def _extract_json(raw: str) -> Any:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try extracting the outermost JSON object or array
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = text.find(open_ch)
            end = text.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    pass
        raise LLMTranslationError(f"Could not parse JSON from LLM response: {text[:200]}")


class LLMClient:
    """Async LLM client: Gemini -> xAI Grok -> Groq -> local Ollama."""

    def __init__(self, backend: str = LLM_DEFAULT_BACKEND, timeout: int = LLM_TIMEOUT):
        self.backend = (backend or "auto").lower()
        self.client = httpx.AsyncClient(timeout=timeout, follow_redirects=True)
        self.ollama_model = LLM_OLLAMA_MODEL
        self._resolved_backend: Optional[str] = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        await self.client.aclose()

    async def _probe_ollama(self) -> Optional[str]:
        try:
            resp = await self.client.get(f"{LLM_OLLAMA_URL.rstrip('/')}/api/tags", timeout=1.5)
            if resp.status_code != 200:
                return None
            models = resp.json().get("models") or []
            if not models:
                return None
            if not self.ollama_model:
                self.ollama_model = models[0].get("name", "")
            return "ollama" if self.ollama_model else None
        except Exception:
            return None

    async def detect_backend(self) -> Optional[str]:
        """Resolve which LLM backend is usable right now, or None."""
        if self._resolved_backend is not None:
            return self._resolved_backend or None

        if self.backend == "none":
            self._resolved_backend = ""
            return None

        if self.backend in ("gemini", "auto") and os.environ.get("GEMINI_API_KEY"):
            self._resolved_backend = "gemini"
            return "gemini"
        if self.backend == "gemini":
            return None

        if self.backend in ("xai", "grok", "auto") and os.environ.get("XAI_API_KEY"):
            self._resolved_backend = "xai"
            return "xai"
        if self.backend in ("xai", "grok"):
            return None

        if self.backend in ("groq", "auto") and os.environ.get("GROQ_API_KEY"):
            self._resolved_backend = "groq"
            return "groq"
        if self.backend == "groq":
            return None

        if self.backend in ("ollama", "auto"):
            found = await self._probe_ollama()
            if found:
                self._resolved_backend = found
                return found

        self._resolved_backend = ""
        return None

    async def _call_gemini(self, system: str, user: str) -> str:
        key = os.environ.get("GEMINI_API_KEY", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_GEMINI_MODEL}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        resp = await self.client.post(url, headers={"x-goog-api-key": key}, json=payload)
        if resp.status_code != 200:
            raise LLMTranslationError(f"Gemini HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            raise LLMTranslationError(f"Unexpected Gemini payload: {exc}") from exc

    async def _call_openai_compat(self, provider: str, url: str, key: str, model: str, system: str, user: str) -> str:
        payload = {
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        resp = await self.client.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload)
        if resp.status_code != 200:
            raise LLMTranslationError(f"{provider} HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMTranslationError(f"Unexpected {provider} payload: {exc}") from exc

    async def _call_xai(self, system: str, user: str) -> str:
        return await self._call_openai_compat(
            "xAI",
            "https://api.x.ai/v1/chat/completions",
            os.environ.get("XAI_API_KEY", ""),
            LLM_XAI_MODEL,
            system,
            user,
        )

    async def _call_groq(self, system: str, user: str) -> str:
        return await self._call_openai_compat(
            "Groq",
            "https://api.groq.com/openai/v1/chat/completions",
            os.environ.get("GROQ_API_KEY", ""),
            LLM_GROQ_MODEL,
            system,
            user,
        )

    async def _call_ollama(self, system: str, user: str) -> str:
        url = f"{LLM_OLLAMA_URL.rstrip('/')}/api/chat"
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        resp = await self.client.post(url, json=payload)
        if resp.status_code != 200:
            raise LLMTranslationError(f"Ollama HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        try:
            return data["message"]["content"]
        except KeyError as exc:
            raise LLMTranslationError(f"Unexpected Ollama payload: {exc}") from exc

    async def complete_json(self, system: str, user: str) -> Any:
        backend = await self.detect_backend()
        if not backend:
            raise LLMTranslationError("No LLM backend available")
        if backend == "gemini":
            raw = await self._call_gemini(system, user)
        elif backend == "xai":
            raw = await self._call_xai(system, user)
        elif backend == "groq":
            raw = await self._call_groq(system, user)
        else:
            raw = await self._call_ollama(system, user)
        return _extract_json(raw)

    async def build_translation_brief(
        self,
        metadata,
        texts: List[str],
        source_lang: str,
        target_lang: str,
    ) -> dict:
        """Extract topic, tone, and consistent term glossary before translating."""
        fallback = {"topic": "", "tone": "natural spoken", "glossary": {}}
        if not texts:
            return fallback
        title = getattr(metadata, "title", "") if metadata else ""
        desc = (getattr(metadata, "description", "") or "")[:400] if metadata else ""
        sample = texts[:20]
        system = (
            "You are a localization director preparing a dubbing brief. "
            "Return valid JSON only with keys: topic (string), tone (string), "
            "glossary (object mapping key source terms/names to target terms)."
        )
        user = json.dumps(
            {
                "source_lang": source_lang or "auto",
                "target_lang": target_lang,
                "title": title,
                "description": desc,
                "sample_lines": sample,
            },
            ensure_ascii=False,
        )
        try:
            data = await self.complete_json(system, user)
            if not isinstance(data, dict):
                return fallback
            return {
                "topic": str(data.get("topic", "")),
                "tone": str(data.get("tone", "natural spoken")),
                "glossary": data.get("glossary") if isinstance(data.get("glossary"), dict) else {},
            }
        except Exception as exc:
            log.debug("Translation brief generation skipped (%s)", exc)
            return fallback

    async def translate_segments(
        self,
        segments: list,
        brief: dict,
        source_lang: str,
        target_lang: str,
        batch_size: int = 20,
    ) -> List[str]:
        """Translate segments in batches with speaker context, glossary, and spoken-length targets."""
        cps = SPEECH_CHARS_PER_SEC.get((target_lang or "en").lower(), SPEECH_CHARS_PER_SEC["en"])
        system = (
            f"You are an expert video dubbing script translator from {source_lang or 'auto'} to {target_lang}. "
            "Translate naturally for spoken voiceover, preserve tone and glossary terms, "
            "and aim near each line's target_chars so speech matches video timing. "
            'Return valid JSON object only: {"translations": ["...", ...]} with the exact same count and order as input items.'
        )

        out: List[str] = []
        for i in range(0, len(segments), batch_size):
            batch = segments[i : i + batch_size]
            items = [
                {
                    "id": idx,
                    "speaker": getattr(seg, "speaker", 0) or 0,
                    "target_chars": max(8, int(max(seg.duration, 0.5) * cps * SPEECH_BUDGET_SLACK)),
                    "text": seg.source_text,
                }
                for idx, seg in enumerate(batch)
            ]
            user = json.dumps({"brief": brief, "items": items}, ensure_ascii=False)
            data = await self.complete_json(system, user)
            translations = data.get("translations") if isinstance(data, dict) else data
            if not isinstance(translations, list) or len(translations) != len(batch):
                raise LLMTranslationError(
                    f"Expected {len(batch)} translations, got {len(translations) if isinstance(translations, list) else type(translations)}"
                )
            out.extend(str(t).strip() for t in translations)
        return out

    async def rewrite_for_timing(self, items: List[dict], brief: dict, target_lang: str) -> List[str]:
        """Paraphrase outlier dub lines so spoken TTS duration matches the video time slot."""
        if not items:
            return []
        system = (
            f"You are a dubbing isochrony editor writing natural spoken {target_lang}. "
            "Rewrite each line to match target_s (around target_chars) "
            "while keeping core meaning and energy intact — NEVER chop off sentences awkwardly. "
            'Return valid JSON object only: {"rewrites": ["...", ...]} in the exact same count and order as items.'
        )
        user = json.dumps({"brief": brief, "items": items}, ensure_ascii=False)
        data = await self.complete_json(system, user)
        rewrites = data.get("rewrites") if isinstance(data, dict) else data
        if not isinstance(rewrites, list) or len(rewrites) != len(items):
            raise LLMTranslationError(
                f"Expected {len(items)} rewrites, got {len(rewrites) if isinstance(rewrites, list) else type(rewrites)}"
            )
        return [str(r).strip() for r in rewrites]
