"""GPU VRAM lifecycle manager and CUDA architecture compatibility guard."""

import gc
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch

log = logging.getLogger(__name__)


def is_cuda_usable() -> tuple[bool, str]:
    """Verify CUDA is available AND the installed PyTorch supports this GPU's compute arch.

    Catches Blackwell (e.g. RTX 5060 sm_120) running on older cu121/cu124 wheels
    before downstream Whisper/Demucs kernels fail with 'no kernel image'.
    """
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        name = torch.cuda.get_device_name(0)
        arch_list = set(torch.cuda.get_arch_list() or [])
    except Exception as exc:
        return False, f"CUDA probe failed: {exc}"

    sm_tag = f"sm_{major}{minor}"
    ptx_tag = f"compute_{major}{minor}"
    if arch_list and sm_tag not in arch_list and ptx_tag not in arch_list:
        return (
            False,
            f"{name} requires {sm_tag}, which is not in this PyTorch build's supported arches. "
            "Falling back to CPU (upgrade to PyTorch cu128+ for GPU acceleration).",
        )
    return True, f"{name} ({sm_tag})"


def select_device(warn_fn=None) -> str:
    """Return 'cuda' only when CUDA is both present and arch-compatible, else 'cpu'."""
    ok, info = is_cuda_usable()
    if ok:
        return "cuda"
    if torch.cuda.is_available() and warn_fn is not None:
        warn_fn(info)
    elif torch.cuda.is_available():
        log.warning(info)
    return "cpu"


def release_caches(device: str = "cpu") -> None:
    """Run Python GC and release PyTorch CUDA allocator cache when on GPU."""
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            try:
                ipc_collect()
            except Exception:
                pass


@contextmanager
def gpu_stage(name: str, device: str = "cpu") -> Iterator[None]:
    """Scope a GPU model stage so VRAM is explicitly reclaimed before the next stage."""
    log.debug("Entering GPU stage %s (device=%s)", name, device)
    try:
        yield
    finally:
        release_caches(device)
        log.debug("Exited GPU stage %s; caches released", name)
