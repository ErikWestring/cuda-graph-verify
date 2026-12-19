"""CUDA-graph async host side, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from cgeval.adapters._src_capture import (
    DENSE_FRAME_CAP,
    FIELD_NAMES,
    PHASE_CODE_IDX,
    WD_MULT_IDX,
    GraphState,
    build_state,
    capture_graph,
    capture_train_graph,
    validate_config_for_cudagraph,
    warmup_and_restore,
)
from cgeval.adapters._src_trainer import FFT_TAIL_DEFAULT, _is_metrics_step, _ReplayProgress, save_fft
from cgeval.adapters.source_config import ExperimentConfig

# >>> source src/grokking/runtimes/cudagraph/trainer_zero_cpu.py:55-125 @1db9f078
class _AsyncWriter:
    """Pinned host mirrors + one FIFO worker thread for checkpoints and metric windows."""

    def __init__(self, st: GraphState, out_dir: Path, config_obj: dict[str, Any]) -> None:
        self._st = st
        self._out_dir = out_dir
        self._config_obj = config_obj
        self.metrics_host = torch.empty_like(st.metrics_storage, device="cpu").pin_memory()
        self.fft_host = torch.empty_like(st.fft_storage, device="cpu").pin_memory()
        self._ckpt_bufs: list[torch.Tensor | None] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._ckpt_job: Future[None] | None = None
        self._jobs: list[Future[None]] = []
        (out_dir / "scalars.jsonl").write_text("")

    def snapshot_checkpoint(self, step: int) -> None:
        if self._ckpt_job is not None:
            self._ckpt_job.result()  # pinned ckpt buffers are reused
        tree = {"model_state": self._st.model.state_dict(), "optimizer_state": self._st.optimizer.state_dict()}
        leaves, spec = tree_flatten(tree)
        if self._ckpt_bufs is None:
            self._ckpt_bufs = [
                torch.empty_like(x, device="cpu").pin_memory() if isinstance(x, torch.Tensor) else None for x in leaves
            ]
        host_leaves: list[Any] = []
        for leaf, buf in zip(leaves, self._ckpt_bufs, strict=True):
            if buf is None:
                host_leaves.append(leaf)
                continue
            buf.copy_(leaf, non_blocking=True)
            host_leaves.append(buf)
        event = torch.cuda.Event()
        event.record()
        payload = {"step": step, **tree_unflatten(host_leaves, spec), "config": self._config_obj}
        self._ckpt_job = self._submit(self._write_checkpoint, event, payload, step)

    def flush_window(self, rows: tuple[int, int], frames: tuple[int, int], steps: list[int]) -> None:
        """D2H copy of metric rows [a, b) and FFT frames [fa, fb); rows for ``steps`` appended off-thread."""
        a, b = rows
        fa, fb = frames
        if b > a:
            self.metrics_host[a:b].copy_(self._st.metrics_storage[a:b], non_blocking=True)
        if fb > fa:
            self.fft_host[fa:fb].copy_(self._st.fft_storage[fa:fb], non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._submit(self._append_rows, event, steps)

    def close(self) -> None:
        for job in self._jobs:
            job.result()  # re-raises a writer failure on the training thread
        self._executor.shutdown(wait=True)

    def _submit(self, fn: Any, *args: Any) -> Future[None]:
        job: Future[None] = self._executor.submit(fn, *args)
        self._jobs.append(job)
        return job

    def _write_checkpoint(self, event: torch.cuda.Event, payload: dict[str, Any], step: int) -> None:
        event.synchronize()
        path = self._out_dir / f"checkpoint_{step}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.rename(path)

    def _append_rows(self, event: torch.cuda.Event, steps: list[int]) -> None:
        event.synchronize()
        with (self._out_dir / "scalars.jsonl").open("a") as f:
            for step in steps:
                row = self.metrics_host[step].tolist()
                f.write(json.dumps({"step": step, **dict(zip(FIELD_NAMES, row, strict=True))}) + "\n")
# <<< source

# >>> source src/grokking/runtimes/cudagraph/trainer_zero_cpu.py:46-53 @1db9f078
__all__ = ["DEFAULT_FLUSH_EVERY", "train_cudagraph_zero_cpu"]

DEFAULT_FLUSH_EVERY = 5000


def _fft_tail(cfg: ExperimentConfig) -> int:
    return cfg.schedule.wd_spike.end_phase_extra_steps if cfg.schedule.wd_spike.enabled else FFT_TAIL_DEFAULT

# <<< source

# >>> source src/grokking/runtimes/cudagraph/trainer_zero_cpu.py:126-256 @1db9f078


class _LaggedPhaseReader:
    """phase_code + wd_mult at boundary b, read on the host at boundary b + 1 (no sync)."""

    def __init__(self) -> None:
        self._buf = torch.empty(2, 2, dtype=torch.float32).pin_memory()
        self._events = [torch.cuda.Event(), torch.cuda.Event()]
        self._pending: tuple[int, int] | None = None  # (slot, step)

    def take(self) -> tuple[int, float, float] | None:
        if self._pending is None:
            return None
        slot, step = self._pending
        self._pending = None
        self._events[slot].synchronize()  # recorded one checkpoint interval ago
        phase, wd_mult = self._buf[slot].tolist()
        return step, phase, wd_mult

    def enqueue(self, st: GraphState, step: int) -> None:
        slot = 0 if self._pending is None or self._pending[0] == 1 else 1
        self._buf[slot, 0].copy_(st.metrics_storage[step, PHASE_CODE_IDX], non_blocking=True)
        self._buf[slot, 1].copy_(st.metrics_storage[step, WD_MULT_IDX], non_blocking=True)
        self._events[slot].record()
        self._pending = (slot, step)


def _on_boundary(
    st: GraphState, cfg: ExperimentConfig, prog: _ReplayProgress, reader: _LaggedPhaseReader, step: int
) -> None:
    """Official ``_on_checkpoint_boundary`` with the lagged phase read (see module doc)."""
    tail = _fft_tail(cfg)
    seen = reader.take()
    if seen is not None:
        seen_step, phase, wd_mult = seen
        if not prog.dense_off and prog.grok_step is None and phase >= 4.0:
            prog.grok_step = seen_step
        if st.spike_enabled and (wd_mult > 1.0) != prog.spike_on:
            prog.spike_on = wd_mult > 1.0
            state = "ENGAGED" if prog.spike_on else "released -> 1x"
            print(f"[wd-spike] step {seen_step + 1:5d}  wd_mult={wd_mult:.1f}  ({state})")
    if not prog.dense_off:
        past_grok = prog.grok_step is not None and (step - prog.grok_step) >= tail
        if past_grok or prog.fft_idx >= DENSE_FRAME_CAP:
            prog.dense_off = True
            prog.fft_every_cur = cfg.logging.sparse_fft_every
            why = f"grokked+{tail}" if past_grok else "dense-frame cap"
            print(f"[fft]     dense window closed at step {step + 1} ({why})")
    lg = cfg.logging
    if not prog.past_long_step and step + 1 >= lg.long_run_step and cfg.training.total_steps > lg.long_run_step:
        prog.past_long_step = True
        if prog.dense_off:
            prog.fft_every_cur = lg.fft_every_long
        print(f"[long-run] step {step + 1}: FFT -> every {lg.fft_every_long}, ckpt -> every {lg.ckpt_every_long}")
    if not prog.dense_off or st.spike_enabled:
        reader.enqueue(st, step)


def _replay_loop(
    st: GraphState,
    cfg: ExperimentConfig,
    graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph | None],
    writer: _AsyncWriter,
    flush_every: int,
) -> _ReplayProgress:
    g_full, g_light = graphs
    total_steps = cfg.training.total_steps
    ckpt_every = cfg.logging.ckpt_every
    prog = _ReplayProgress(fft_steps_log=[], scalar_steps=[])
    reader = _LaggedPhaseReader()
    win_row, win_frame, win_step_idx = 0, 0, 0

    for step in range(total_steps):
        if g_light is None or _is_metrics_step(step, ckpt_every, total_steps, cfg, prog):
            g_full.replay()
            st.metrics_storage[step].copy_(st.static_flat)  # D2D async
            prog.scalar_steps.append(step)
            if step % prog.fft_every_cur == 0 and prog.fft_idx < st.max_fft_frames:
                st.fft_storage[prog.fft_idx].copy_(st.fft_flat)  # D2D async
                prog.fft_steps_log.append(step)
                prog.fft_idx += 1
        else:
            g_light.replay()

        if (step + 1) % ckpt_every == 0:
            writer.snapshot_checkpoint(step + 1)
            _on_boundary(st, cfg, prog, reader, step)
            if prog.past_long_step:
                ckpt_every = cfg.logging.ckpt_every_long
        if (step + 1) % flush_every == 0 or step == total_steps - 1:
            writer.flush_window((win_row, step + 1), (win_frame, prog.fft_idx), prog.scalar_steps[win_step_idx:])
            win_row, win_frame, win_step_idx = step + 1, prog.fft_idx, len(prog.scalar_steps)
    return prog


def train_cudagraph_zero_cpu(
    cfg: ExperimentConfig, seed: int, device_index: int, out_dir: Path, flush_every: int = DEFAULT_FLUSH_EVERY
) -> dict[str, Any]:
    """Drop-in for ``train_cudagraph``: same staging files, no in-loop host sync."""
    validate_config_for_cudagraph(cfg)
    if _fft_tail(cfg) <= 0:
        raise ValueError("cudagraph_zero_cpu needs an FFT dense tail > 0 (lagged grok read); got 0")
    if flush_every < 1:
        raise ValueError(f"flush_every must be >= 1, got {flush_every}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device_index)
    timings: dict[str, Any] = {}

    t = time.monotonic()
    st = build_state(cfg, seed, f"cuda:{device_index}")
    warmup_and_restore(st)
    g_full = capture_graph(st)
    g_light = capture_train_graph(st, g_full.pool()) if cfg.logging.metrics_every > 1 else None
    torch.cuda.synchronize()
    timings["setup_s"] = round(time.monotonic() - t, 3)

    writer = _AsyncWriter(st, out_dir, json.loads(cfg.to_json()))
    t = time.monotonic()
    prog = _replay_loop(st, cfg, (g_full, g_light), writer, flush_every)
    writer.close()
    timings["replay_s"] = round(time.monotonic() - t, 3)
    steps_per_s = cfg.training.total_steps / max(timings["replay_s"], 1e-9)
    print(f"[train]   {cfg.training.total_steps} steps in {timings['replay_s']:.1f}s ({steps_per_s:.0f} steps/s)")

    n_frames = len(prog.fft_steps_log)
    save_fft(out_dir / "fft.pt", writer.fft_host[:n_frames].clone(), prog.fft_steps_log, cfg)
    timings["steps_per_s"] = round(steps_per_s, 1)
    timings["flush_every"] = flush_every
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[timings] {timings}")
    return timings
# <<< source
