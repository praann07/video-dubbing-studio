"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server."""

import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Any, Dict, Optional

from youtube_auto_dub import __version__
from youtube_auto_dub.downloader import _safe_video_id
from youtube_auto_dub.lip_sync import lip_sync_status
from youtube_auto_dub.llm_client import LLMClient
from youtube_auto_dub.settings import (
    CACHE_DIR,
    DEFAULT_GENDER,
    DEFAULT_TTS_ENGINE,
    LLM_DEFAULT_BACKEND,
    REPORTS_DIR,
)
from youtube_auto_dub.vram import is_cuda_usable

_TOOLS = [
    {
        "name": "check_environment",
        "description": "Inspect local GPU CUDA compatibility, active LLM backend, and lip-sync worker readiness.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_runs",
        "description": "List all completed dubbing runs and their timing/critic summaries from reports/.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_run_report",
        "description": "Fetch the full JSON report (stages, critic metrics, output path) for a video_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"video_id": {"type": "string", "description": "YouTube video ID"}},
            "required": ["video_id"],
        },
    },
    {
        "name": "dub_video",
        "description": "Run the end-to-end dubbing pipeline on a YouTube URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "YouTube video URL"},
                "lang": {"type": "string", "default": "en", "description": "Target language code"},
                "mode": {"type": "string", "enum": ["sub", "dub", "both"], "default": "both"},
                "quality": {"type": "string", "enum": ["fast", "studio"], "default": "studio"},
                "tts_engine": {"type": "string", "enum": ["edge", "qwen"], "default": DEFAULT_TTS_ENGINE},
                "llm_backend": {
                    "type": "string",
                    "enum": ["auto", "gemini", "xai", "groq", "ollama", "none"],
                    "default": LLM_DEFAULT_BACKEND,
                },
                "preserve_bg": {"type": "boolean", "default": True},
                "lip_sync": {"type": "boolean", "default": False},
            },
            "required": ["url"],
        },
    },
    {
        "name": "rewrite_segment",
        "description": "Update a single dubbed segment's text and re-synthesize + re-mux the video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_id": {"type": "string"},
                "index": {"type": "integer"},
                "translated_text_dub": {"type": "string"},
                "translated_text_sub": {"type": "string"},
            },
            "required": ["video_id", "index", "translated_text_dub"],
        },
    },
]


def _ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _text_result(payload: Any) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    return {"content": [{"type": "text", "text": text}]}


async def _call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "check_environment":
        gpu_ok, gpu_detail = is_cuda_usable()
        async with LLMClient("auto") as client:
            llm_backend = await client.detect_backend()
        return _text_result(
            {
                "gpu": {"usable": gpu_ok, "detail": gpu_detail},
                "llm": {"backend": llm_backend or "google-fallback"},
                "lipsync": lip_sync_status(),
            }
        )

    if name == "list_runs":
        runs = []
        if REPORTS_DIR.exists():
            for p in sorted(REPORTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    runs.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return _text_result(runs)

    if name == "get_run_report":
        vid = _safe_video_id(args.get("video_id", ""))
        p = REPORTS_DIR / f"{vid}.json"
        if not p.exists():
            raise ValueError(f"No report found for {vid}")
        return _text_result(json.loads(p.read_text(encoding="utf-8")))

    if name == "dub_video":
        from youtube_auto_dub.pipeline import run as run_pipeline

        ns = SimpleNamespace(
            url=args["url"],
            lang=args.get("lang", "en"),
            lang_sub=None,
            lang_dub=None,
            lang_src=None,
            mode=args.get("mode", "both"),
            gender=DEFAULT_GENDER,
            whisper_model=None,
            quality=args.get("quality", "studio"),
            browser=None,
            tts_engine=args.get("tts_engine", DEFAULT_TTS_ENGINE),
            voice_theme=None,
            auto_clone=False,
            no_tempo=False,
            no_vad=False,
            no_diarize=False,
            n_speakers=None,
            preserve_bg=args.get("preserve_bg", True),
            lip_sync=args.get("lip_sync", False),
            llm_backend=args.get("llm_backend", LLM_DEFAULT_BACKEND),
            output_dir=None,
        )
        await run_pipeline(ns)
        return _text_result({"status": "completed", "url": args["url"]})

    if name == "rewrite_segment":
        from dashboard.server import SegmentPatch, patch_segment

        vid = _safe_video_id(args["video_id"])
        if not (CACHE_DIR / vid / "studio_segments.json").exists():
            raise ValueError(f"No studio_segments.json cached for {vid}")
        res = await patch_segment(
            vid,
            int(args["index"]),
            SegmentPatch(
                translated_text_dub=args.get("translated_text_dub"),
                translated_text_sub=args.get("translated_text_sub"),
            ),
        )
        return _text_result(json.loads(res.body.decode("utf-8")))

    raise KeyError(name)


async def handle_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        return _ok(
            req_id,
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "youtube-auto-dub", "version": __version__},
            },
        )

    if method == "ping":
        return _ok(req_id, {})

    if method == "tools/list":
        return _ok(req_id, {"tools": _TOOLS})

    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            result = await _call_tool(tool_name, arguments)
            return _ok(req_id, result)
        except KeyError:
            return _err(req_id, -32601, f"Unknown tool: {tool_name}")
        except Exception as exc:
            return _err(req_id, -32000, str(exc))

    return _err(req_id, -32601, f"Method not found: {method}")


async def serve_stdio() -> None:
    """Line-delimited JSON-RPC 2.0 loop over stdin/stdout."""
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps(_err(None, -32700, f"Parse error: {exc}")) + "\n")
            sys.stdout.flush()
            continue
        resp = await handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main() -> None:
    asyncio.run(serve_stdio())


if __name__ == "__main__":
    main()
