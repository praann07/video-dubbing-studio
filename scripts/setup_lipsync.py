#!/usr/bin/env python3
"""Setup isolated .venv-lipsync (Wav2Lip) and optional Blackwell cu128 PyTorch upgrade."""

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_VENV = _ROOT / ".venv-lipsync"
_VENDOR = _ROOT / "vendor"
_WAV2LIP = _VENDOR / "Wav2Lip"

_S3FD_URL = "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"
_WAV2LIP_GAN_URL = "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Cached: {dest}")
        return
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, str(dest))


def upgrade_main_torch_cu128() -> None:
    """Upgrade the active venv's PyTorch to cu128 for NVIDIA RTX 50-series (sm_120)."""
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "torch",
            "torchvision",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ]
    )


def setup_lipsync(cu128: bool = False) -> None:
    if shutil.which("git") is None:
        raise RuntimeError("git is required on PATH to clone Wav2Lip")

    _VENDOR.mkdir(parents=True, exist_ok=True)
    if not _WAV2LIP.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/Rudrabha/Wav2Lip.git", str(_WAV2LIP)])

    if not _VENV.exists():
        _run([sys.executable, "-m", "venv", str(_VENV)])

    vpy = _VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"])

    torch_idx = "https://download.pytorch.org/whl/cu128" if cu128 else "https://download.pytorch.org/whl/cu121"
    _run([str(vpy), "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", torch_idx])
    _run([str(vpy), "-m", "pip", "install", "numpy<2.0", "opencv-python", "librosa==0.9.2", "scipy", "tqdm", "numba"])

    _download(_WAV2LIP_GAN_URL, _WAV2LIP / "checkpoints" / "wav2lip_gan.pth")
    _download(_S3FD_URL, _WAV2LIP / "face_detection" / "detection" / "sfd" / "s3fd.pth")
    print("\nIsolated Lip-Sync worker ready! Run youtube-auto-dub with --lip-sync.")


def main() -> None:
    p = argparse.ArgumentParser(description="Setup isolated .venv-lipsync worker and optional RTX 50-series cu128 PyTorch")
    p.add_argument("--cu128", action="store_true", help="Use PyTorch cu128 wheels (recommended for RTX 5060 sm_120)")
    p.add_argument("--upgrade-main-torch", action="store_true", help="Also upgrade main venv PyTorch to cu128")
    args = p.parse_args()

    if args.upgrade_main_torch:
        upgrade_main_torch_cu128()
    setup_lipsync(cu128=args.cu128)


if __name__ == "__main__":
    main()
