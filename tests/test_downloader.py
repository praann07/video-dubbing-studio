"""Tests for the yt-dlp download wrapper's pure helpers."""

from youtube_auto_dub.downloader import _safe_video_id


class TestSafeVideoId:
    def test_youtube_id_unchanged(self):
        assert _safe_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_path_traversal_neutralised(self):
        safe = _safe_video_id("../../etc/passwd")
        assert "/" not in safe and "\\" not in safe
        assert not safe.startswith("..")

    def test_dots_only_becomes_fallback(self):
        assert _safe_video_id("..") == "video"

    def test_shell_metachars_neutralised(self):
        safe = _safe_video_id("abc; rm -rf /")
        assert ";" not in safe and "/" not in safe and " " not in safe
