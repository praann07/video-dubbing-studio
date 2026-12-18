"""FastAPI dashboard server — SSE event stream, runs API, media serving, static build."""

import asyncio
import json
import time
import webbrowser
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from youtube_auto_dub.settings import CACHE_DIR, OUTPUT_DIR, REPORTS_DIR, TEMP_DIR

app = FastAPI(title="YouTube Auto Dub Dashboard", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND_BUILD = Path(__file__).parent / "frontend" / "dist"


# ── Runs API ────────────────────────────────────────────────────────────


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
    p = REPORTS_DIR / f"{video_id}.json"
    if not p.exists():
        raise HTTPException(404, f"No report for {video_id}")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/runs/{video_id}/events")
async def stream_events(video_id: str, replay: bool = False):
    """
    SSE stream: live-tail events.jsonl for an active run, or replay a finished one.
    The client receives text/event-stream with JSON payloads.
    """
    events_file = TEMP_DIR / video_id / "events.jsonl"

    async def _generate() -> AsyncGenerator[str, None]:
        if not events_file.exists():
            yield f"data: {json.dumps({'type': 'error', 'detail': 'No events file found'})}\n\n"
            return

        with open(events_file, "r", encoding="utf-8") as f:
            # Replay existing lines first
            for line in f:
                line = line.strip()
                if line:
                    yield f"data: {line}\n\n"
                    if replay:
                        await asyncio.sleep(0.05)  # slight delay for replay effect

            if replay:
                yield f"data: {json.dumps({'type': 'replay_done'})}\n\n"
                return

            # Live tail: keep reading new lines as they appear
            while True:
                line = f.readline()
                if line:
                    line = line.strip()
                    if line:
                        yield f"data: {line}\n\n"
                        # Check if run is done
                        try:
                            ev = json.loads(line)
                            if ev.get("stage") == "render" and ev.get("type") == "done":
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
    p = CACHE_DIR / video_id / f"{video_id}.wav"
    if not p.exists():
        raise HTTPException(404, "Original audio not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.get("/api/media/{video_id}/dubbed")
async def get_dubbed_audio(video_id: str):
    # Check temp first (active run), then cache
    for candidate in [
        TEMP_DIR / video_id / "dub_final.wav",
        CACHE_DIR / video_id / "dub_final.wav",
    ]:
        if candidate.exists():
            return FileResponse(str(candidate), media_type="audio/wav")
    raise HTTPException(404, "Dubbed audio not found")


@app.get("/api/media/{video_id}/subtitles")
async def get_subtitles(video_id: str):
    p = TEMP_DIR / video_id / "subtitles.srt"
    if not p.exists():
        raise HTTPException(404, "Subtitles not found")
    return FileResponse(str(p), media_type="text/plain; charset=utf-8")


@app.get("/api/media/{video_id}/output")
async def get_output_video(video_id: str):
    """Find the output MP4 for this video_id."""
    matches = list(OUTPUT_DIR.glob(f"*_{video_id}.mp4"))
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
        # Delay slightly so the server is up before the browser hits it
        def _open():
            time.sleep(1.2)
            webbrowser.open(f"http://{host}:{port}")

        import threading
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    start_server()
