"""FastAPI dashboard server — job runner, SSE event stream, segment editor, media serving, static build."""

import asyncio
import json
import re
import shutil
import time
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncGenerator, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from youtube_auto_dub import events
from youtube_auto_dub.audio_processing import (
    align_segments,
    build_align_info,
    finalize_audio,
    overlay_dub,
    probe_duration,
    render_video,
    write_srt,
)
from youtube_auto_dub.downloader import _safe_video_id
from youtube_auto_dub.lip_sync import lip_sync_status
from youtube_auto_dub.llm_client import LLMClient
from youtube_auto_dub.pipeline import run as run_pipeline
from youtube_auto_dub.settings import (
    AUDIO_DEFAULT_AMBIENT_GAIN,
    CACHE_DIR,
    DEFAULT_GENDER,
    DEFAULT_TTS_ENGINE,
    LLM_DEFAULT_BACKEND,
    OUTPUT_DIR,
    REPORTS_DIR,
    TEMP_DIR,
    VOICE_MIN_FILE_SIZE,
    SubtitleSegment,
)
from youtube_auto_dub.speech_synthesis import pick_voice, speak_edge, speak_qwen, tts_cache_key
from youtube_auto_dub.vram import is_cuda_usable

app = FastAPI(title="YouTube Auto Dub Studio", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND_BUILD = Path(__file__).parent / "frontend" / "dist"
_ACTIVE_JOBS: dict[str, dict] = {}


class RunRequest(BaseModel):
    url: str
    mode: str = "both"
    lang: str = "en"
    sub_lang: Optional[str] = None
    dub_lang: Optional[str] = None
    gender: str = DEFAULT_GENDER
    whisper_model: Optional[str] = None
    quality: str = "fast"
    tts_engine: str = DEFAULT_TTS_ENGINE
    llm_backend: str = LLM_DEFAULT_BACKEND
    preserve_bg: bool = False
    lip_sync: bool = False
    no_diarize: bool = False


class SegmentPatch(BaseModel):
    translated_text_dub: Optional[str] = None
    translated_text_sub: Optional[str] = None


def _extract_video_id(url: str) -> str:
    """Extract a YouTube video id from common URL shapes without making network calls."""
    text = (url or "").strip()
    patterns = (
        r"[?&]v=([\w-]{6,})",
        r"youtu\.be/([\w-]{6,})",
        r"youtube\.com/(?:shorts|embed|live)/([\w-]{6,})",
    )
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return _safe_video_id(m.group(1))
    return _safe_video_id(f"job_{int(time.time())}")


def _clean_vid(video_id: str) -> str:
    vid = _safe_video_id(video_id)
    if vid != video_id or not vid:
        raise HTTPException(400, "Invalid video_id")
    return vid


# ── System API ──────────────────────────────────────────────────────────


@app.get("/api/system")
async def get_system_status():
    """Return local GPU, LLM backend, and Lip-Sync readiness for the Studio UI."""
    gpu_ok, gpu_detail = is_cuda_usable()
    llm_backend = None
    async with LLMClient("auto") as client:
        llm_backend = await client.detect_backend()
    return JSONResponse(
        {
            "gpu": {"usable": gpu_ok, "detail": gpu_detail},
            "llm": {"backend": llm_backend or "google-fallback"},
            "lipsync": lip_sync_status(),
            "active_jobs": [
                {"video_id": k, "status": v["status"], "url": v["url"]}
                for k, v in _ACTIVE_JOBS.items()
                if v["status"] == "running"
            ],
        }
    )


# ── Runs API ────────────────────────────────────────────────────────────


@app.post("/api/runs", status_code=202)
async def launch_run(req: RunRequest):
    """Launch a dubbing pipeline run in the background and return its video_id for SSE tailing."""
    url = (req.url or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Valid http(s) YouTube URL is required")

    video_id = _extract_video_id(url)
    if video_id in _ACTIVE_JOBS and _ACTIVE_JOBS[video_id]["status"] == "running":
        raise HTTPException(409, f"Job for {video_id} is already running")

    # Pre-initialize events file so the frontend EventSource can connect immediately
    events.init(video_id, int(time.time()))
    events.emit("queued", "start", detail=url, video_id=video_id)

    args = SimpleNamespace(
        url=url,
        lang=req.lang,
        lang_sub=req.sub_lang,
        lang_dub=req.dub_lang,
        lang_src=None,
        mode=req.mode,
        gender=req.gender,
        whisper_model=req.whisper_model,
        quality=req.quality,
        browser=None,
        tts_engine=req.tts_engine,
        voice_theme=None,
        auto_clone=False,
        no_tempo=False,
        no_vad=False,
        no_diarize=req.no_diarize,
        n_speakers=None,
        preserve_bg=req.preserve_bg,
        lip_sync=req.lip_sync,
        llm_backend=req.llm_backend,
        output_dir=None,
    )

    _ACTIVE_JOBS[video_id] = {"status": "running", "url": url, "started_at": time.time()}

    async def _runner():
        try:
            await run_pipeline(args)
            _ACTIVE_JOBS[video_id]["status"] = "done"
        except Exception as exc:
            _ACTIVE_JOBS[video_id]["status"] = "error"
            _ACTIVE_JOBS[video_id]["error"] = str(exc)
            events.emit("pipeline", "error", detail=str(exc), recoverable=False)

    asyncio.create_task(_runner())
    return JSONResponse({"video_id": video_id, "status": "started"}, status_code=202)


@app.get("/api/runs")
async def list_runs():
    """Return all past runs from reports/ with metadata."""
    runs = []
    if REPORTS_DIR.exists():
        for p in sorted(REPORTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                runs.append(data)
            except Exception:
                continue
    return JSONResponse(runs)


@app.get("/api/runs/{video_id}")
async def get_run(video_id: str):
    """Return the report for a specific video_id."""
    vid = _clean_vid(video_id)
    p = REPORTS_DIR / f"{vid}.json"
    if not p.exists():
        raise HTTPException(404, f"No report for {vid}")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/runs/{video_id}/segments")
async def get_segments(video_id: str):
    """Return editable segment metadata for a completed run."""
    vid = _clean_vid(video_id)
    p = CACHE_DIR / vid / "studio_segments.json"
    if not p.exists():
        raise HTTPException(404, f"No editable segments cached for {vid}")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.patch("/api/runs/{video_id}/segments/{index}")
async def patch_segment(video_id: str, index: int, patch: SegmentPatch):
    """Update a segment's translation, re-synthesize only that clip, and re-mux the final video."""
    vid = _clean_vid(video_id)
    vdir = CACHE_DIR / vid
    seg_file = vdir / "studio_segments.json"
    if not seg_file.exists():
        raise HTTPException(404, f"No editable segments cached for {vid}")

    state = json.loads(seg_file.read_text(encoding="utf-8"))
    raw_segs = state.get("segments", [])
    if index < 0 or index >= len(raw_segs):
        raise HTTPException(404, f"Segment {index} out of range")

    target_seg = raw_segs[index]
    dub_changed = patch.translated_text_dub is not None and patch.translated_text_dub.strip() != target_seg.get("translated_text_dub")
    sub_changed = patch.translated_text_sub is not None and patch.translated_text_sub.strip() != target_seg.get("translated_text_sub")

    if patch.translated_text_dub is not None:
        target_seg["translated_text_dub"] = patch.translated_text_dub.strip()
    if patch.translated_text_sub is not None:
        target_seg["translated_text_sub"] = patch.translated_text_sub.strip()

    # Rebuild SubtitleSegment list
    segments = [
        SubtitleSegment(
            index=s["index"],
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=s.get("speaker"),
            source_text=s["source_text"],
            translated_text_sub=s.get("translated_text_sub"),
            translated_text_dub=s.get("translated_text_dub"),
            tts_audio_path=Path(s["tts_audio_path"]) if s.get("tts_audio_path") else None,
        )
        for s in raw_segs
    ]

    mode = state.get("mode", "both")
    dub_lang = state.get("dub_lang", "en")
    gender = state.get("gender", DEFAULT_GENDER)
    tts_engine = state.get("tts_engine", DEFAULT_TTS_ENGINE)
    preserve_bg = bool(state.get("preserve_bg", False))
    use_tempo = bool(state.get("use_tempo", True))

    video_path = next((p for p in vdir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mkv", ".webm")), None)
    audio_path = vdir / f"{vid}.wav"
    if not video_path or not audio_path.exists():
        raise HTTPException(404, "Cached source media missing for re-render")

    # Re-synthesize ONLY the edited clip when dub text changed
    if dub_changed and mode in ("dub", "both"):
        seg = segments[index]
        tts_dir = vdir / "tts"
        tts_dir.mkdir(parents=True, exist_ok=True)
        voice = "" if tts_engine == "qwen" else pick_voice(dub_lang, gender)
        clip_path = tts_dir / tts_cache_key(tts_engine, voice, "", seg.translated_text_dub or "")
        if not clip_path.exists() or clip_path.stat().st_size < VOICE_MIN_FILE_SIZE:
            if tts_engine == "qwen":
                await speak_qwen(seg.translated_text_dub or "", clip_path, language=dub_lang, device="cpu")
            else:
                await speak_edge(seg.translated_text_dub or "", voice, clip_path)
        seg.tts_audio_path = clip_path
        target_seg["tts_audio_path"] = str(clip_path)

    # Re-assemble dub audio
    dub_final = vdir / "dub_final.wav"
    if (dub_changed or not dub_final.exists()) and mode in ("dub", "both"):
        run_tmp = TEMP_DIR / vid
        run_tmp.mkdir(parents=True, exist_ok=True)
        if use_tempo:
            raw_mix = run_tmp / "dub_raw_edit.wav"
            dur = probe_duration(video_path) or max((s.end for s in segments), default=1.0)
            align_segments(build_align_info(segments), dur, raw_mix)
            amb = vdir / f"{vid}_no_vocals.wav"
            finalize_audio(
                raw_mix,
                audio_path,
                dub_final,
                match_loudness=True,
                mix_ambient=preserve_bg,
                ambient_gain=AUDIO_DEFAULT_AMBIENT_GAIN if preserve_bg else 0.0,
                ambient_path=amb if amb.exists() else None,
            )
        else:
            overlay_dub(audio_path, segments, dub_final)

    # Re-write SRT if needed
    srt_path = vdir / "subtitles.srt"
    if mode in ("sub", "both") and (sub_changed or not srt_path.exists()):
        run_tmp = TEMP_DIR / vid
        run_tmp.mkdir(parents=True, exist_ok=True)
        tmp_srt = run_tmp / "subtitles.srt"
        write_srt(segments, tmp_srt, show_speaker=any(s.speaker is not None for s in segments))
        shutil.copy2(tmp_srt, srt_path)

    # Re-mux video output
    out_matches = list(OUTPUT_DIR.glob(f"*_{vid}.mp4"))
    out_path = out_matches[0] if out_matches else OUTPUT_DIR / state.get("output_name", f"Output_{mode}_L-{dub_lang}_{vid}.mp4")
    render_video(
        video_path=video_path,
        subtitle_path=srt_path if mode in ("sub", "both") and srt_path.exists() else None,
        dub_audio_path=dub_final if mode in ("dub", "both") and dub_final.exists() else None,
        output_path=out_path,
    )

    seg_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return JSONResponse({"status": "updated", "segment": target_seg, "output": out_path.name})


@app.get("/api/runs/{video_id}/events")
async def stream_events(video_id: str, replay: bool = False):
    """SSE stream: live-tail events.jsonl for an active run, or replay a finished one."""
    vid = _clean_vid(video_id)
    events_file = TEMP_DIR / vid / "events.jsonl"

    async def _generate() -> AsyncGenerator[str, None]:
        if not events_file.exists():
            yield f"data: {json.dumps({'type': 'error', 'detail': 'No events file found'})}\n\n"
            return

        with open(events_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield f"data: {line}\n\n"
                    if replay:
                        await asyncio.sleep(0.05)

            if replay:
                yield f"data: {json.dumps({'type': 'replay_done'})}\n\n"
                return

            while True:
                line = f.readline()
                if line:
                    line = line.strip()
                    if line:
                        yield f"data: {line}\n\n"
                        try:
                            ev = json.loads(line)
                            if (ev.get("stage") == "render" and ev.get("type") == "done") or (
                                ev.get("stage") == "pipeline" and ev.get("type") == "error"
                            ):
                                yield f"data: {json.dumps({'type': 'stream_done'})}\n\n"
                                return
                        except Exception:
                            pass
                else:
                    await asyncio.sleep(0.25)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Media API ───────────────────────────────────────────────────────────


@app.get("/api/media/{video_id}/original")
async def get_original_audio(video_id: str):
    vid = _clean_vid(video_id)
    p = CACHE_DIR / vid / f"{vid}.wav"
    if not p.exists():
        raise HTTPException(404, "Original audio not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.get("/api/media/{video_id}/dubbed")
async def get_dubbed_audio(video_id: str):
    vid = _clean_vid(video_id)
    for candidate in [
        CACHE_DIR / vid / "dub_final.wav",
        TEMP_DIR / vid / "dub_final.wav",
    ]:
        if candidate.exists():
            return FileResponse(str(candidate), media_type="audio/wav")
    raise HTTPException(404, "Dubbed audio not found")


@app.get("/api/media/{video_id}/subtitles")
async def get_subtitles(video_id: str):
    vid = _clean_vid(video_id)
    for candidate in (CACHE_DIR / vid / "subtitles.srt", TEMP_DIR / vid / "subtitles.srt"):
        if candidate.exists():
            return FileResponse(str(candidate), media_type="text/plain; charset=utf-8")
    raise HTTPException(404, "Subtitles not found")


@app.get("/api/media/{video_id}/output")
async def get_output_video(video_id: str):
    vid = _clean_vid(video_id)
    matches = list(OUTPUT_DIR.glob(f"*_{vid}.mp4"))
    if not matches:
        raise HTTPException(404, "Output video not found")
    return FileResponse(str(matches[0]), media_type="video/mp4")


# ── Static frontend ─────────────────────────────────────────────────────

if _FRONTEND_BUILD.exists():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_BUILD / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        index = _FRONTEND_BUILD / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(404, "Frontend not built. Run: cd dashboard/frontend && npm run build")

else:
    @app.get("/")
    async def no_frontend():
        return JSONResponse(
            {"message": "Dashboard API running. Build the frontend: cd dashboard/frontend && npm install && npm run build"},
            status_code=200,
        )


# ── Server launcher ─────────────────────────────────────────────────────


def start_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True):
    """Start uvicorn and optionally open the browser."""
    if open_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(f"http://{host}:{port}")

        import threading

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    start_server()
