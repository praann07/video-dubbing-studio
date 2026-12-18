"""Tests for isolated Lip-Sync worker adapter and status probe."""

from types import SimpleNamespace

import youtube_auto_dub.lip_sync as ls


def test_lip_sync_status_detects_isolated_worker(monkeypatch, tmp_path):
    worker_py = tmp_path / "python.exe"
    worker_py.write_bytes(b"py")
    worker_script = tmp_path / "lipsync_worker.py"
    worker_script.write_text("# worker", encoding="utf-8")
    ckpt = tmp_path / "wav2lip_gan.pth"
    ckpt.write_bytes(b"weights")

    monkeypatch.setattr(ls.shutil, "which", lambda name: None)
    monkeypatch.setattr(ls, "_isolated_worker_paths", lambda: (worker_py, worker_script, ckpt))

    status = ls.lip_sync_status()
    assert status["available"] is True
    assert status["engine"] == "wav2lip-worker"


def test_lip_sync_status_reports_not_installed(monkeypatch, tmp_path):
    monkeypatch.setattr(ls.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        ls,
        "_isolated_worker_paths",
        lambda: (tmp_path / "missing_py", tmp_path / "missing_worker.py", tmp_path / "missing.pth"),
    )
    status = ls.lip_sync_status()
    assert status["available"] is False
    assert status["engine"] is None


def test_try_lip_sync_runs_isolated_worker_when_present(monkeypatch, tmp_path):
    worker_py = tmp_path / "python.exe"
    worker_py.write_bytes(b"py")
    worker_script = tmp_path / "lipsync_worker.py"
    worker_script.write_text("# worker", encoding="utf-8")
    ckpt = tmp_path / "wav2lip_gan.pth"
    ckpt.write_bytes(b"weights")

    monkeypatch.setattr(ls.shutil, "which", lambda name: None)
    monkeypatch.setattr(ls, "_isolated_worker_paths", lambda: (worker_py, worker_script, ckpt))

    calls = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(cmd)
        out = tmp_path / "out.mp4"
        out.write_bytes(b"x" * 2048)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ls.subprocess, "run", fake_run)
    result = ls.try_lip_sync(tmp_path / "v.mp4", tmp_path / "a.wav", tmp_path / "out.mp4")
    assert result == tmp_path / "out.mp4"
    assert calls and str(worker_py) == calls[0][0]
