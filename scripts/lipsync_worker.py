#!/usr/bin/env python3
"""Isolated Lip-Sync subprocess worker — executed inside .venv-lipsync."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_WAV2LIP_DIR = _ROOT / "vendor" / "Wav2Lip"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wav2Lip inside isolated .venv-lipsync")
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--face-batch", type=int, default=8, help="8 GB VRAM-safe batch size")
    parser.add_argument("--wav2lip-batch", type=int, default=32)
    args = parser.parse_args()

    infer = _WAV2LIP_DIR / "inference.py"
    if not infer.exists():
        sys.stderr.write(f"Wav2Lip inference.py missing at {infer}. Run scripts/setup_lipsync.py.\n")
        return 2

    cmd = [
        sys.executable,
        str(infer),
        "--checkpoint_path",
        str(Path(args.checkpoint).resolve()),
        "--face",
        str(Path(args.video).resolve()),
        "--audio",
        str(Path(args.audio).resolve()),
        "--outfile",
        str(Path(args.out).resolve()),
        "--face_det_batch_size",
        str(args.face_batch),
        "--wav2lip_batch_size",
        str(args.wav2lip_batch),
        "--resize_factor",
        "1",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_WAV2LIP_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run(cmd, cwd=str(_WAV2LIP_DIR), env=env)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
