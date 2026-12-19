"""Verbatim excerpt of the reference trainer's ``src/grokking/infra/gpu_preflight.py``.

The source's GPU exclusivity check (refuse a GPU another process computes on, devices matched by
PCI bus id), its NVML peak-VRAM sampler and the device lookup by name. Never edit below the first
marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import os
import threading

import pynvml
import torch


# >>> source src/grokking/infra/gpu_preflight.py:20-112 @1db9f078
class GPUBusyError(RuntimeError):
    """The target GPU has foreign compute processes; timings and VRAM would be shared."""


def _nvml_handle(device_index: int) -> object:
    props = torch.cuda.get_device_properties(device_index)
    # pci_* exist at runtime (torch>=2.1) but are missing from the type stubs.
    bus = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0".upper()
    for j in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(j)
        nv_bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
        nv_bus = nv_bus.decode() if isinstance(nv_bus, bytes) else nv_bus
        if nv_bus.upper() == bus:
            return handle
    raise RuntimeError(f"cuda:{device_index} ({props.name}, bus {bus}) not found via NVML")


def assert_gpu_clean(device_index: int) -> None:
    """Raise GPUBusyError if any other process runs CUDA compute on ``device_index``.

    Set ALLOW_BUSY_GPU=1 for a deliberate shared run (e.g. a correctness-only comparison).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; GPU training cannot run")
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(f"cuda:{device_index} does not exist ({torch.cuda.device_count()} devices)")
    if os.environ.get("ALLOW_BUSY_GPU"):
        return
    pynvml.nvmlInit()
    try:
        handle = _nvml_handle(device_index)
        others = [p for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid != os.getpid()]
    finally:
        pynvml.nvmlShutdown()
    if others:
        name = torch.cuda.get_device_name(device_index)
        listing = ", ".join(f"pid {p.pid} ({(p.usedGpuMemory or 0) >> 20} MiB)" for p in others)
        raise GPUBusyError(
            f"cuda:{device_index} ({name}) is busy: {listing}. Wait for it, pick another GPU, "
            "or set ALLOW_BUSY_GPU=1 for a deliberate shared run."
        )


class DeviceMemPeak:
    """Peak device-level used VRAM (NVML, every process) sampled every ``period_s`` on a thread.

    Resident memory, unlike torch.cuda.max_memory_allocated(), which miscounts vLLM's cumem pool
    under sleep-mode offload (34.7 GiB "peak" on a 31.8 GiB GPU). Use on a GPU the job
    owns alone, or the peak includes foreign processes.
    """

    def __init__(self, device_index: int, period_s: float = 0.5) -> None:
        self._device_index = device_index
        self._period_s = period_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self.peak_bytes = 0

    def __enter__(self) -> DeviceMemPeak:
        pynvml.nvmlInit()
        handle = _nvml_handle(self._device_index)
        self._thread = threading.Thread(target=self._sample, args=(handle,), daemon=True)
        self._thread.start()
        return self

    def _sample(self, handle: object) -> None:
        try:
            while not self._stop.is_set():
                self.peak_bytes = max(self.peak_bytes, int(pynvml.nvmlDeviceGetMemoryInfo(handle).used))
                self._stop.wait(self._period_s)
        except BaseException as exc:  # re-raised on the caller's thread in __exit__
            self._error = exc

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        pynvml.nvmlShutdown()
        if self._error is not None:
            raise RuntimeError(f"NVML peak sampler on cuda:{self._device_index} failed") from self._error

    @property
    def peak_gib(self) -> float:
        return self.peak_bytes / 2**30


def torch_index_for(gpu_name: str) -> int:
    """Torch index of the first device whose name contains ``gpu_name`` (e.g. "4090")."""
    for index in range(torch.cuda.device_count()):
        if gpu_name in torch.cuda.get_device_name(index):
            return index
    raise RuntimeError(f"no CUDA device matches {gpu_name!r}")
# <<< source
