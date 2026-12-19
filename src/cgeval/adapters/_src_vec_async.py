"""No-sync vectorized trainer, pasted verbatim from the reference trainer (see source_excerpts.toml).

``replay_loop_async`` and ``train_vectorized_async`` of ``runtimes/cudagraph/vectorized_async.py``:
the only ``torch.cuda.synchronize()`` is after the last step. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import IO, Any, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
import torch

from cgeval.adapters._src_async_checkpoint import (
    AsyncSeedCheckpointWriter,
    CheckpointState,
    checkpoint_bytes,
    side_d2h,
)
from cgeval.adapters._src_resume_state import (
    ResumableState,
    ResumeState,
    load_resume_state,
    restore_device_state,
    save_resume_state,
)
from cgeval.adapters._src_vec_capture import _SPECTRUM_THIN, build_vec_state, capture_graphs
from cgeval.adapters._src_vec_trainer import (
    _async_flush_work,
    _open_fft_writers,
    _open_writers,
    _write_chunk,
)
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.core._src_tracker import FrequencyIdentityTracker
from cgeval.core._src_vectorized import _FIELD_IDX

# >>> source src/grokking/runtimes/cudagraph/vectorized_async.py:57-376 @1db9f078
__all__ = [
    "VEC_ROWS",
    "AsyncReplay",
    "ReplayState",
    "Replayable",
    "RowFormat",
    "dump_resume",
    "flush_window_steps",
    "replay_loop_async",
    "restore_resume",
    "train_vectorized_async",
]


class ReplayState(CheckpointState, Protocol):
    """Device buffers the async loop reads: ``VecState`` and ``vec_adj.AdjState`` both fit."""

    @property
    def modulus(self) -> int: ...
    @property
    def static_row(self) -> torch.Tensor: ...
    @property
    def metrics_storage(self) -> torch.Tensor: ...
    @property
    def fft_flat(self) -> torch.Tensor: ...
    @property
    def fft_host(self) -> torch.Tensor: ...
    @property
    def erank_host(self) -> torch.Tensor: ...
    @property
    def grad_W_in_ref(self) -> torch.Tensor | None: ...


@dataclass(frozen=True)
class RowFormat:
    """How a runtime turns a metrics chunk into scalars.jsonl rows (field layout differs)."""

    write_chunk: Callable[[list[IO[str]], torch.Tensor, list[int]], None]
    test_acc_idx: int


VEC_ROWS = RowFormat(_write_chunk, _FIELD_IDX["test_acc"])

# Device staging per buffer (two buffers alternate). Sets the flush window: a window ends when
# the staged FFT/erank frames + checkpoints would exceed this. 1 GiB ~ 4k steps at 16 seeds.
_STAGING_BUDGET_BYTES = 1 << 30


def flush_window_steps(vst: ReplayState, cfg: ExperimentConfig, budget_bytes: int = _STAGING_BUDGET_BYTES) -> int:
    """Steps per flush window so one device staging buffer stays within ``budget_bytes``."""
    fft_every, ckpt_every = cfg.logging.sparse_fft_every, cfg.logging.ckpt_every
    fft_frame = vst.fft_flat[0].numel() * vst.n_seeds * 2  # staged fp16, like the host frames
    erank_frame = vst.erank_host[0].numel() * 2
    per_step = fft_frame / fft_every + erank_frame / (fft_every * _SPECTRUM_THIN) + checkpoint_bytes(vst) / ckpt_every
    window = int(budget_bytes // per_step) // ckpt_every * ckpt_every  # whole checkpoints per window
    if window < ckpt_every:
        raise ValueError(f"staging budget {budget_bytes} B holds < 1 checkpoint interval ({per_step:.0f} B/step)")
    return min(window, cfg.training.total_steps)


class _Flusher:
    """Per-run host state; the writer thread owns writers/trackers/stores."""

    def __init__(self, vst: ReplayState, cfg: ExperimentConfig, out_dir: Path, rows: RowFormat, window: int) -> None:
        n = vst.n_seeds
        self.vst = vst
        self.rows = rows
        self.n_seeds = n
        self.fft_every = cfg.logging.sparse_fft_every
        self.writers = _open_writers(out_dir, n)
        self.fft_writers = _open_fft_writers(out_dir, n)
        self.d_mlp = int(vst.fft_flat.shape[1])
        self.trackers = [FrequencyIdentityTracker(d_mlp=self.d_mlp, modulus=vst.modulus) for _ in range(n)]
        self.dom_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n)]
        self.pr_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n)]
        self.spec_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n)]
        self.spec_steps: list[int] = []
        self.all_fft_steps: list[int] = []
        self.window = window
        n_frames = -(-self.window // self.fft_every) + 2
        n_erank = n_frames // _SPECTRUM_THIN + 2
        fft_shape = (n_frames, *vst.fft_host.shape[1:])
        erank_shape = (n_erank, *vst.erank_host.shape[1:])
        dev = vst.fft_flat.device
        self.fft_dev = [torch.empty(fft_shape, dtype=vst.fft_host.dtype, device=dev) for _ in range(2)]
        self.erank_dev = [torch.empty(erank_shape, dtype=vst.erank_host.dtype, device=dev) for _ in range(2)]
        self.fft_host = torch.empty(fft_shape, dtype=vst.fft_host.dtype, pin_memory=True)
        self.erank_host = torch.empty(erank_shape, dtype=vst.erank_host.dtype, pin_memory=True)
        self.copied: list[torch.cuda.Event | None] = [None, None]
        self.copy_stream = torch.cuda.Stream()
        # one pinned mirror of metrics_storage, allocated once: windows use disjoint rows, and
        # a per-flush pinned alloc (cudaHostAlloc) can stall the stream
        self.metrics_host = _pinned_like(vst.metrics_storage)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future: Future[None] | None = None

    def claim(self, buf: int) -> None:
        """Before the first write into device buffer ``buf``: GPU-side wait on its last copy."""
        if (copied := self.copied[buf]) is not None:
            torch.cuda.current_stream().wait_event(copied)  # finished a window ago -> no stall

    def submit(self, rows: tuple[int, int], row_steps: list[int], buf: int, fft: tuple[list[int], list[int]]) -> None:
        """One side-stream D2H of the window (rows + device buffer ``buf``); thread writes it."""
        lo, hi = rows
        nf, ne = len(fft[0]), len(fft[1])
        self.wait()  # host mirrors are single; the previous window's writer must be done
        chunk = self.metrics_host[lo:hi]
        pairs = [(chunk, self.vst.metrics_storage[lo:hi])]
        pairs += [(self.fft_host[:nf], self.fft_dev[buf][:nf]), (self.erank_host[:ne], self.erank_dev[buf][:ne])]
        event = side_d2h(pairs, self.copy_stream)
        self.copied[buf] = event
        self.all_fft_steps.extend(fft[0])
        self.future = self.executor.submit(self._work, event, chunk, list(row_steps[lo:hi]), fft)

    def wait(self) -> None:
        if self.future is not None:
            self.future.result()
            self.future = None

    def _work(
        self, event: torch.cuda.Event, chunk: torch.Tensor, steps: list[int], fft: tuple[list[int], list[int]]
    ) -> None:
        event.synchronize()
        self.rows.write_chunk(self.writers, chunk, steps)
        fft_steps, erank_steps = fft
        if not fft_steps:
            return
        test_acc = {st: chunk[r, :, self.rows.test_acc_idx].numpy() for r, st in enumerate(steps)}
        frames = self.fft_host[: len(fft_steps)].numpy().copy()
        erank = self.erank_host[: len(erank_steps)].numpy().copy() if erank_steps else None
        _async_flush_work(
            self.fft_writers, self.trackers, self.dom_store, self.pr_store, self.spec_store,
            self.spec_steps, frames, fft_steps, self.vst.modulus, self.fft_every, test_acc,
            erank, erank_steps, self.n_seeds,
        )  # fmt: skip

    def close(self, out_dir: Path) -> None:
        self.wait()
        self.executor.shutdown(wait=True)
        for w in (*self.writers, *self.fft_writers):
            w.close()
        _write_fft_npz(self, out_dir)


def _pinned_like(t: torch.Tensor) -> torch.Tensor:
    return torch.empty(t.shape, dtype=t.dtype, pin_memory=True)


def _write_fft_npz(fl: _Flusher, out_dir: Path) -> None:
    """Same per-seed fft_identity.npz / fft_spectrum.npz as ``vectorized._replay_loop``."""
    steps_arr = np.asarray(fl.all_fft_steps, dtype=np.int32)
    spec_steps_arr = np.asarray(fl.spec_steps, dtype=np.int32)
    n_freqs = int(fl.vst.fft_flat.shape[2])
    for s in range(fl.n_seeds):
        dom = np.stack(fl.dom_store[s]) if fl.dom_store[s] else np.zeros((0, fl.d_mlp), dtype=np.int16)
        pr = np.stack(fl.pr_store[s]) if fl.pr_store[s] else np.zeros((0, fl.d_mlp), dtype=np.float16)
        fft_dir = out_dir / f"seed_{s}" / "metrics" / "fft"
        np.savez_compressed(fft_dir / "fft_identity.npz", steps=steps_arr, dominant_freq=dom, power_ratio=pr)
        spec = np.stack(fl.spec_store[s]) if fl.spec_store[s] else np.zeros((0, fl.d_mlp, n_freqs), dtype=np.float16)
        np.savez_compressed(fft_dir / "fft_spectrum.npz", steps=spec_steps_arr, spectrum=spec)


class Replayable(Protocol):
    """A CUDA graph, or a composite of graphs replayed in order (``vectorized_split``)."""

    def replay(self) -> None: ...


class AsyncReplay(NamedTuple):
    windows: list[tuple[int, float]]  # (end_step, gpu_ms) per flush window
    trackers: list[FrequencyIdentityTracker]  # per seed, for the resume-state dump


def restore_resume(vst: ResumableState, resume_from: Path | None, run_seeds: list[int]) -> ResumeState | None:
    """Load ``resume_from`` and copy it into the captured ``vst`` (call after capture)."""
    if resume_from is None:
        return None
    resume = load_resume_state(resume_from)
    if resume.seeds != run_seeds:
        raise ValueError(f"resume seeds {resume.seeds} != run seeds {run_seeds}")
    # After capture: copy_ into the captured tensors keeps their graph addresses.
    restore_device_state(vst, resume)
    return resume


def dump_resume(
    out_dir: Path,
    vst: ResumableState,
    trackers: list[FrequencyIdentityTracker],
    cfg: ExperimentConfig,
    run_seeds: list[int],
) -> None:
    """``resume_state.pt`` after the loop's final sync, outside replay_s: no host work in the run."""
    save_resume_state(
        out_dir / "resume_state.pt", vst, trackers, (cfg.training.total_steps, run_seeds, cfg.model_dump_json())
    )


def replay_loop_async(
    vst: ReplayState,
    graphs: tuple[Replayable, Replayable | None],
    cfg: ExperimentConfig,
    out_dir: Path,
    *,
    rows: RowFormat = VEC_ROWS,
    staging_budget_bytes: int = _STAGING_BUDGET_BYTES,
    resume: ResumeState | None = None,
) -> AsyncReplay:
    """Step/row/FFT cadence identical to ``vectorized._replay_loop`` and
    ``vec_adj._replay_loop_adj``; no in-loop sync. ``rows`` picks the scalars layout.

    Windows are timed with CUDA events on the compute stream (read only after the final sync) —
    the flush-stall measurement. ``resume`` (already restored into ``vst``) starts
    the loop at ``resume.step`` with row labels absolute and continues the trackers.
    """
    g_full, g_light = graphs
    total, me, fft_every = cfg.training.total_steps, cfg.logging.metrics_every, cfg.logging.sparse_fft_every
    start = 0 if resume is None else resume.step
    if start >= total:
        raise ValueError(f"resume step {start} >= total_steps {total}: nothing to run")
    ckpt_every = cfg.logging.ckpt_every
    ckpt_dirs = [out_dir / f"seed_{s}" / "checkpoints" for s in range(vst.n_seeds)]
    for d in ckpt_dirs:
        d.mkdir(parents=True, exist_ok=True)
    fl = _Flusher(vst, cfg, out_dir, rows, flush_window_steps(vst, cfg, staging_budget_bytes))
    if resume is not None:
        for tracker, tracker_state in zip(fl.trackers, resume.trackers, strict=True):
            tracker.load_state_dict(tracker_state)
    ckpt = AsyncSeedCheckpointWriter(vst, cfg, ckpt_dirs, max_staged=fl.window // ckpt_every + 1)
    window_cap, erank_cap = int(fl.fft_dev[0].shape[0]), int(fl.erank_dev[0].shape[0])
    row_steps: list[int] = []
    flushed, buf = 0, 0
    fft_steps: list[int] = []
    erank_steps: list[int] = []
    t0 = time.monotonic()
    marks: list[tuple[int, torch.cuda.Event]] = [(start, _timing_event())]
    try:
        for step in range(start, total):
            if g_light is None or step % me == 0 or step == total - 1:
                g_full.replay()
                vst.metrics_storage[len(row_steps)].copy_(vst.static_row)
                row_steps.append(step)
                if step % fft_every == 0 and len(fft_steps) < window_cap:
                    if not fft_steps:
                        fl.claim(buf)
                    fl.fft_dev[buf][len(fft_steps)].copy_(vst.fft_flat)
                    fft_steps.append(step)
                    if (step // fft_every) % _SPECTRUM_THIN == 0 and len(erank_steps) < erank_cap:
                        assert vst.grad_W_in_ref is not None  # set at capture time
                        fl.erank_dev[buf][len(erank_steps)].copy_(vst.grad_W_in_ref)
                        erank_steps.append(step)
            else:
                g_light.replay()
            if (step + 1) % ckpt_every == 0:
                ckpt.snapshot(step + 1)
            if (step + 1) % fl.window == 0 or step == total - 1:
                ckpt.flush()
                fl.submit((flushed, len(row_steps)), row_steps, buf, (fft_steps, erank_steps))
                flushed, buf = len(row_steps), 1 - buf
                fft_steps, erank_steps = [], []
                marks.append((step + 1, _timing_event()))
                print(f"[step {step + 1:6d}/{total}]  {(step + 1 - start) / (time.monotonic() - t0):.0f} steps/s")
        torch.cuda.synchronize()
    finally:
        ckpt.close()
        fl.close(out_dir)
    windows = [(b_step, a.elapsed_time(b)) for (_, a), (b_step, b) in pairwise(marks)]
    return AsyncReplay(windows, fl.trackers)


def _timing_event() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def train_vectorized_async(
    cfg: ExperimentConfig,
    n_seeds: int,
    device_index: int,
    out_dir: Path,
    seeds: list[int] | None = None,
    *,
    staging_budget_bytes: int = _STAGING_BUDGET_BYTES,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Drop-in for ``vectorized.train_vectorized`` using the no-sync replay loop.

    ``resume_from``: ``resume_state.pt`` of an earlier run of the same seeds.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{device_index}"
    torch.cuda.set_device(device_index)
    timings: dict[str, Any] = {}
    t = time.monotonic()
    vst = build_vec_state(cfg, n_seeds, device, seeds=seeds)
    timings["setup_s"] = round(time.monotonic() - t, 3)
    t = time.monotonic()
    graphs = capture_graphs(vst, cfg)
    torch.cuda.synchronize()
    timings["capture_s"] = round(time.monotonic() - t, 3)
    run_seeds = list(range(n_seeds)) if seeds is None else list(seeds)
    resume = restore_resume(vst, resume_from, run_seeds)
    t = time.monotonic()
    windows, trackers = replay_loop_async(
        vst, graphs, cfg, out_dir, staging_budget_bytes=staging_budget_bytes, resume=resume
    )
    timings["replay_s"] = round(time.monotonic() - t, 3)
    start_step = 0 if resume is None else resume.step
    sps = (cfg.training.total_steps - start_step) / max(timings["replay_s"], 1e-9)
    timings["steps_per_s"] = round(sps, 1)
    timings["seed_steps_per_s"] = round(sps * n_seeds, 1)
    print(
        f"[train]   {cfg.training.total_steps} steps × {n_seeds} seeds  in {timings['replay_s']:.1f}s  ({sps:.0f} steps/s, {sps * n_seeds:.0f} seed-steps/s)"
    )
    timings["window_steps"] = windows[0][0] if windows else 0
    timings["windows"] = [{"end_step": st, "gpu_ms": round(ms, 3)} for st, ms in windows]
    dump_resume(out_dir, vst, trackers, cfg, run_seeds)
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    return timings
# <<< source
