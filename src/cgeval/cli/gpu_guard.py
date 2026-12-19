"""Say in one line that a command needs a CUDA GPU, instead of showing a traceback."""

import torch

from cgeval.core.errors import UsageError

__all__ = ["CUDA_MISSING_TEXT", "require_gpu"]

CUDA_MISSING_TEXT = "No CUDA GPUs"  # torch's own wording when none is visible


def require_gpu(what: str, *, instead: str) -> None:
    """Raise ``UsageError`` naming what to do when ``what`` needs a GPU and none is visible."""
    if not torch.cuda.is_available():
        raise UsageError(f"{what} needs a CUDA GPU and none is visible; {instead}")
