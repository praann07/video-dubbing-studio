"""Tests for Studio Dashboard FastAPI endpoints (job launch, system status, segment editor)."""

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

import dashboard.server as srv


def test_extract_video_id_handles_standard_and_short_urls():
    assert srv._extract_video_id("https://www.youtube.com/watch?v=jNQXAC9IVRw") == "jNQXAC9IVRw"
    assert srv._extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=5") == "dQw4w9WgXcQ"
    assert srv._extract_video_id("https://youtube.com/shorts/abcdefghijk") == "abcdefghijk"


def test_get_system_status(monkeypatch):
    monkeypatch.setattr(srv, "is_cuda_usable", lambda: (False, "RTX 5060 requires sm_120"))
    monkeypatch.setattr(srv, "lip_sync_status", lambda: {"available": False, "engine": None, "detail": "not installed"})
    client = TestClient(srv.app)
    res = client.get("/api/system")
    assert res.status_code == 200
    body = res.json()
    assert body["gpu"]["usable"] is False
    assert "sm_120" in body["gpu"]["detail"]
    assert "lipsync" in body


def test_get_and_patch_segments_resynthesizes_one_clip(monkeypatch, tmp_path):
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "output"
    temp_dir = tmp_path / "temp"
    reports_dir = tmp_path / "reports"
    for d in (cache_dir, out_dir, temp_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    vid = "vid12345678"
    vdir = cache_dir / vid
    vdir.mkdir()
    (vdir / f"{vid}.mp4").write_bytes(b"mp4")
    (vdir / f"{vid}.wav").write_bytes(b"wav")
    (vdir / "studio_segments.json").write_text(
        json.dumps(
            {
                "mode": "both",
                "sub_lang": "es",
                "dub_lang": "es",
                "gender": "female",
                "tts_engine": "edge",
                "preserve_bg": False,
                "use_tempo": True,
                "segments": [
                    {
                        "index": 0,
                        "start": 0.0,
                        "end": 2.0,
                        "speaker": 0,
                        "source_text": "Hello",
                        "translated_text_sub": "Hola",
                        "translated_text_dub": "Hola",
                        "tts_audio_path": str(vdir / "tts" / "old.wav"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(srv, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(srv, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(srv, "TEMP_DIR", temp_dir)
    monkeypatch.setattr(srv, "REPORTS_DIR", reports_dir)

    async def fake_speak_edge(text, voice, dest):
        dest.write_bytes(b"new-wav" * 60)

    monkeypatch.setattr(srv, "speak_edge", fake_speak_edge)
    monkeypatch.setattr(srv, "probe_duration", lambda p: 2.0)
    monkeypatch.setattr(srv, "align_segments", lambda info, dur, raw: raw.write_bytes(b"raw"))
    monkeypatch.setattr(srv, "finalize_audio", lambda raw, orig, out, **k: out.write_bytes(b"final"))
    monkeypatch.setattr(
        srv,
        "write_srt",
        lambda segs, p, **k: p.write_text("1\n00:00:00,000 --> 00:00:02,000\nHola amigos\n", encoding="utf-8"),
    )
    monkeypatch.setattr(srv, "render_video", lambda **k: k["output_path"].write_bytes(b"rendered"))

    client = TestClient(srv.app)
    g = client.get(f"/api/runs/{vid}/segments")
    assert g.status_code == 200
    assert g.json()["segments"][0]["translated_text_dub"] == "Hola"

    p = client.patch(f"/api/runs/{vid}/segments/0", json={"translated_text_dub": "Hola amigos", "translated_text_sub": "Hola amigos"})
    assert p.status_code == 200
    assert p.json()["segment"]["translated_text_dub"] == "Hola amigos"

    saved = json.loads((vdir / "studio_segments.json").read_text(encoding="utf-8"))
    assert saved["segments"][0]["translated_text_dub"] == "Hola amigos"
    assert (vdir / "dub_final.wav").exists()


def test_post_runs_rejects_empty_url():
    client = TestClient(srv.app)
    res = client.post("/api/runs", json={"url": ""})
    assert res.status_code == 400


def test_post_runs_launches_background_job(monkeypatch):
    launched = []

    async def fake_run(args):
        launched.append(args.url)

    monkeypatch.setattr(srv, "run_pipeline", fake_run)
    with patch("dashboard.server.asyncio.create_task") as create_task_mock:
        create_task_mock.side_effect = lambda coro: coro.close()
        client = TestClient(srv.app)
        res = client.post("/api/runs", json={"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw", "lang": "es", "quality": "studio"})
        assert res.status_code == 202
        body = res.json()
        assert body["video_id"] == "jNQXAC9IVRw"
        assert body["status"] == "started"
        create_task_mock.assert_called_once()
