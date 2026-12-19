"""Async seed checkpoint writer, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

import gzip
import io
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import torch

from cgeval.adapters._src_vec_trainer import _PHASE_NAMES
from cgeval.adapters.source_config import ExperimentConfig

# >>> source src/grokking/runtimes/cudagraph/async_checkpoint.py:27-170 @1db9f078
__all__ = ["AsyncSeedCheckpointWriter", "CheckpointState", "checkpoint_bytes", "side_d2h"]


class _HasPhaseCode(Protocol):
    @property
    def phase_code(self) -> torch.Tensor: ...


class CheckpointState(Protocol):
    """What the writer reads: ``VecState`` and ``vec_adj.AdjState`` both satisfy it."""

    @property
    def params(self) -> dict[str, torch.Tensor]: ...
    @property
    def fsm(self) -> _HasPhaseCode: ...
    @property
    def n_seeds(self) -> int: ...


def checkpoint_bytes(vst: CheckpointState) -> int:
    """Device bytes one staged snapshot occupies (all seeds' params + phase codes)."""
    params = sum(p.numel() * p.element_size() for p in vst.params.values())
    return params + vst.fsm.phase_code.numel() * vst.fsm.phase_code.element_size()


def side_d2h(pairs: list[tuple[torch.Tensor, torch.Tensor]], copy_stream: torch.cuda.Stream) -> torch.cuda.Event:
    """Enqueue ``dst.copy_(src)`` D2H on ``copy_stream`` after the work already queued on the
    compute stream; the compute stream does not wait (the copy engine overlaps the SMs).

    Returns the event recorded on ``copy_stream`` when the copies are done.
    """
    ready = torch.cuda.Event()
    ready.record()
    done = torch.cuda.Event()
    with torch.cuda.stream(copy_stream):
        copy_stream.wait_event(ready)
        for dst, src in pairs:
            dst.copy_(src, non_blocking=True)
        done.record(copy_stream)
    return done


class AsyncSeedCheckpointWriter:
    """Stage snapshots on the GPU (D2D); move them to the host only at ``flush`` (one D2H).

    Between flushes nothing crosses the PCIe bus. ``flush`` enqueues one D2H of every staged
    snapshot on a side copy stream, so training is not stalled by the transfer; two device
    staging buffers alternate so the next window never overwrites one still being copied
    (the compute stream waits GPU-side on that copy's event, which finished a window ago).
    A worker thread waits on the event and writes per-seed files; the training thread never syncs.
    """

    def __init__(self, vst: CheckpointState, cfg: ExperimentConfig, ckpt_dirs: list[Path], max_staged: int) -> None:
        if len(ckpt_dirs) != vst.n_seeds:
            raise ValueError(f"{len(ckpt_dirs)} ckpt dirs for {vst.n_seeds} seeds")
        if max_staged < 1:
            raise ValueError(f"max_staged must be >= 1, got {max_staged}")
        self._vst = vst
        self._ckpt_dirs = ckpt_dirs
        self._experiment_id = cfg.experiment_id
        self._config_json = cfg.to_json()
        self._dev = [_staging(vst, max_staged) for _ in range(2)]
        self._host = {n: _pinned_like(t) for n, t in self._dev[0].items()}
        self._buf = 0
        self._copied: list[torch.cuda.Event | None] = [None, None]
        self._copy_stream = torch.cuda.Stream()
        self._staged: list[int] = []
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending: Future[None] | None = None

    def snapshot(self, step: int) -> None:
        """Copy params device-to-device into the next staging slot (stream-ordered, no host)."""
        dev = self._dev[self._buf]
        slot = len(self._staged)
        if slot == dev[_PHASE].shape[0]:
            raise RuntimeError(f"checkpoint staging full ({slot} slots) at step {step}; flush more often")
        if slot == 0 and (copied := self._copied[self._buf]) is not None:
            torch.cuda.current_stream().wait_event(copied)  # GPU-side; done a window ago
        for name, p in self._vst.params.items():
            dev[name][slot].copy_(p)
        dev[_PHASE][slot].copy_(self._vst.fsm.phase_code)
        self._staged.append(step)

    def flush(self) -> None:
        """One side-stream D2H of every staged snapshot; files are written off-thread."""
        if not self._staged:
            return
        self.wait()  # the single pinned mirror is reused; the previous write must be done
        k = len(self._staged)
        pairs = [(self._host[n][:k], t[:k]) for n, t in self._dev[self._buf].items()]
        done = side_d2h(pairs, self._copy_stream)
        self._copied[self._buf] = done
        self._pending = self._executor.submit(self._write_all, done, list(self._staged))
        self._staged = []
        self._buf = 1 - self._buf

    def wait(self) -> None:
        if self._pending is not None:
            self._pending.result()  # re-raises a write failure on the training thread
            self._pending = None

    def close(self) -> None:
        self.flush()
        self.wait()
        self._executor.shutdown(wait=True)

    def _write_all(self, event: torch.cuda.Event, steps: list[int]) -> None:
        event.synchronize()
        for slot, step in enumerate(steps):
            self._write(slot, step)

    def _write(self, slot: int, step: int) -> None:
        phase_codes = self._host[_PHASE][slot].tolist()
        for s, ckpt_dir in enumerate(self._ckpt_dirs):
            phase_idx = max(0, min(round(float(phase_codes[s])), len(_PHASE_NAMES) - 1))
            payload: dict[str, Any] = {
                "step": step,
                "model_state": {n: t[slot, s].clone() for n, t in self._host.items() if n != _PHASE},
                "optimizer_state": {},
                "rng_state": {},
                "experiment_id": self._experiment_id,
                "config_json": self._config_json,
                "phase": _PHASE_NAMES[phase_idx],
                "tracker_state": {},
                "fsm_state": {},
            }
            ckpt_path = ckpt_dir / f"step_{step:08d}.pt"
            tmp = ckpt_path.with_suffix(".tmp")
            buf = io.BytesIO()
            torch.save(payload, buf)
            tmp.write_bytes(gzip.compress(buf.getvalue(), compresslevel=1))
            os.replace(tmp, ckpt_path)


_PHASE = "__phase_code__"  # staging key for fsm.phase_code (never a param name)


def _staging(vst: CheckpointState, max_staged: int) -> dict[str, torch.Tensor]:
    src = {**vst.params, _PHASE: vst.fsm.phase_code}
    return {n: torch.empty((max_staged, *t.shape), dtype=t.dtype, device=t.device) for n, t in src.items()}


def _pinned_like(t: torch.Tensor) -> torch.Tensor:
    return torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
# <<< source
