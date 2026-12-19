"""``ForbidHostSync``: implicit and explicit host synchronisation inside the block both raise."""

from collections.abc import Callable

import pytest
import torch

from cgeval.adapters.sync_guard import ForbidHostSync
from cgeval.core.errors import HostSyncError

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]


def _item() -> None:
    torch.ones(2, device="cuda")[0].item()


def _device_synchronize() -> None:
    torch.cuda.synchronize()


def _event_synchronize() -> None:
    event = torch.cuda.Event()
    event.record()
    event.synchronize()


@pytest.mark.parametrize("call", [_item, _device_synchronize, _event_synchronize])
def test_a_host_sync_inside_the_block_raises(call: Callable[[], None]) -> None:
    with pytest.raises(HostSyncError), ForbidHostSync():
        call()


def test_synchronize_works_again_after_the_block() -> None:
    with pytest.raises(HostSyncError), ForbidHostSync():
        _device_synchronize()
    _device_synchronize()
    _event_synchronize()
