"""``ForbidHostSync``: a block in which any host synchronisation raises ``HostSyncError``.

The metric window of a CUDA-graph trainer replays and copies on the device only; a ``.item()`` or
``.cpu()`` inside it stalls the host once per step. PyTorch's sync debug mode turns each such read
into an error, so the window is checked by running it, not by reading it. The debug mode flags
implicit syncs only, so ``torch.cuda.synchronize`` and ``Event.synchronize`` raise here too.
"""

import warnings
from contextlib import ExitStack
from types import TracebackType
from unittest.mock import patch

import torch

from cgeval.core.errors import HostSyncError

__all__ = ["ForbidHostSync"]

_SYNC_MESSAGE = "synchronizing"


def _explicit_sync(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError(f"{_SYNC_MESSAGE}: an explicit CUDA synchronize call")


class ForbidHostSync:
    """Context manager: CUDA sync debug mode is on inside; a synchronising call raises."""

    def __init__(self) -> None:
        """Start with no patches applied."""
        self._patches = ExitStack()

    def __enter__(self) -> None:
        """Turn the sync debug mode to ``error`` and make explicit synchronize calls raise."""
        self._patches.enter_context(patch.object(torch.cuda, "synchronize", _explicit_sync))
        self._patches.enter_context(patch.object(torch.cuda.Event, "synchronize", _explicit_sync))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype")
            torch.cuda.set_sync_debug_mode("error")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Restore the default mode; turn a sync error into ``HostSyncError``."""
        torch.cuda.set_sync_debug_mode("default")
        self._patches.close()
        if isinstance(exc, RuntimeError) and _SYNC_MESSAGE in str(exc):
            raise HostSyncError(f"host synchronisation inside the metric window: {exc}") from exc
