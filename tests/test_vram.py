"""Tests for GPU VRAM lifecycle and CUDA architecture compatibility guard."""

from unittest.mock import patch

from youtube_auto_dub.vram import gpu_stage, is_cuda_usable, select_device


def test_cuda_unusable_when_unavailable():
    with patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=False):
        ok, reason = is_cuda_usable()
        assert not ok
        assert "not available" in reason.lower()
        assert select_device() == "cpu"


def test_cuda_unusable_on_unsupported_sm_120():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5060 Laptop GPU"),
        patch("youtube_auto_dub.vram.torch.cuda.get_arch_list", return_value=["sm_50", "sm_86", "sm_90"]),
    ):
        ok, reason = is_cuda_usable()
        assert not ok
        assert "sm_120" in reason
        assert select_device() == "cpu"


def test_cuda_usable_when_arch_supported():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_capability", return_value=(8, 6)),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_name", return_value="RTX 3060"),
        patch("youtube_auto_dub.vram.torch.cuda.get_arch_list", return_value=["sm_80", "sm_86", "sm_90"]),
    ):
        ok, _ = is_cuda_usable()
        assert ok
        assert select_device() == "cuda"


def test_cuda_usable_when_ptx_supported():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("youtube_auto_dub.vram.torch.cuda.get_device_name", return_value="RTX 5060"),
        patch("youtube_auto_dub.vram.torch.cuda.get_arch_list", return_value=["sm_90", "compute_120"]),
    ):
        ok, _ = is_cuda_usable()
        assert ok
        assert select_device() == "cuda"


def test_gpu_stage_empties_cache_on_cuda():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=True),
        patch("youtube_auto_dub.vram.torch.cuda.empty_cache") as empty_mock,
    ):
        with gpu_stage("whisper", "cuda"):
            pass
        empty_mock.assert_called_once()


def test_gpu_stage_noop_on_cpu():
    with (
        patch("youtube_auto_dub.vram.torch.cuda.is_available", return_value=False),
        patch("youtube_auto_dub.vram.torch.cuda.empty_cache") as empty_mock,
    ):
        with gpu_stage("whisper", "cpu"):
            pass
        empty_mock.assert_not_called()
