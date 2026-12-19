"""Vectorized trainer, run side, pasted verbatim from the reference trainer (see source_excerpts.toml).

The replay loop, its writers and flushes and ``train_vectorized`` of
``runtimes/cudagraph/vectorized.py``. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import IO, Any

import numpy as np
import numpy.typing as npt
import torch

from cgeval.adapters._src_resume_state import (
    ResumeState,
    load_resume_state,
    restore_device_state,
    save_resume_state,
)
from cgeval.adapters._src_vec_capture import (
    _FLUSH_EVERY,
    _SPECTRUM_THIN,
    VecState,
    build_vec_state,
    capture_graphs,
)
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.core._src_neuron_spectrum import frequency_state_from_spectrum
from cgeval.core._src_spectral_rows import FftScalarsRow
from cgeval.core._src_tracker import FrequencyIdentityTracker
from cgeval.core._src_vectorized import _FIELD_IDX, FIELD_NAMES

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:999-1510 @1db9f078
# ── Replay loop ────────────────────────────────────────────────────────────────


def _open_writers(out_dir: Path, n_seeds: int) -> list[IO[str]]:
    """Open per-seed scalars.jsonl files for writing.

    Args:
        out_dir: Root output directory containing seed_N subdirectories.
        n_seeds: Number of seed files to open.

    Returns:
        List of open file handles, one per seed.
    """
    writers: list[IO[str]] = []
    for s in range(n_seeds):
        d = out_dir / f"seed_{s}" / "metrics"
        d.mkdir(parents=True, exist_ok=True)
        writers.append(open(d / "scalars.jsonl", "w"))
    return writers


def _open_fft_writers(out_dir: Path, n_seeds: int) -> list[IO[str]]:
    """Open per-seed FFT scalars.jsonl files for writing.

    Args:
        out_dir: Root output directory containing seed_N subdirectories.
        n_seeds: Number of seed files to open.

    Returns:
        List of open file handles for FFT scalars, one per seed.
    """
    writers: list[IO[str]] = []
    for s in range(n_seeds):
        d = out_dir / f"seed_{s}" / "metrics" / "fft"
        d.mkdir(parents=True, exist_ok=True)
        writers.append(open(d / "fft_scalars.jsonl", "w"))
    return writers


def _write_chunk(writers: list[IO[str]], chunk: torch.Tensor, steps: list[int]) -> None:
    """Write metric chunk to per-seed JSONL files.

    Args:
        writers: Open file handles, one per seed.
        chunk: CPU tensor [n_rows, N, n_fields] of metric values.
        steps: Training step numbers for the rows (length n_rows).
    """
    for r, step in enumerate(steps):
        for s, w in enumerate(writers):
            rec = {"step": step, **dict(zip(FIELD_NAMES, chunk[r, s].tolist(), strict=True))}
            rec["generalization_gap"] = rec["test_loss"] - rec["train_loss"]
            w.write(json.dumps(rec) + "\n")
    for w in writers:
        w.flush()


def _effective_rank(singvals: npt.NDArray[Any]) -> float:
    """Compute entropy-based effective rank from singular values.

    Args:
        singvals: Singular values array.

    Returns:
        Effective rank = exp(entropy of normalized singular value magnitudes).
    """
    s2 = np.asarray(singvals, dtype=np.float64) ** 2
    tot = s2.sum()
    if tot <= 0:
        return float("nan")
    pk = s2 / tot
    pk = pk[pk > 0]
    h = -(pk * np.log(pk)).sum()
    return float(np.exp(h))


def _async_flush_work(
    fft_writers: list[IO[str]],
    trackers: list[FrequencyIdentityTracker],
    dom_store: list[list[npt.NDArray[Any]]],
    pr_store: list[list[npt.NDArray[Any]]],
    spec_store: list[list[npt.NDArray[Any]]],
    spec_steps: list[int],
    frames_cpu: npt.NDArray[Any],
    fft_steps: list[int],
    modulus: int,
    fft_every: int,
    step_to_test_acc: dict[int, npt.NDArray[Any]],
    erank_cpu: npt.NDArray[Any] | None,
    erank_steps: list[int],
    n_seeds: int,
) -> None:
    """Compute effective rank via SVD and call FFT flush; runs in background thread.

    The effective-rank SVD is run eagerly on CPU (not in-graph) because
    ``torch.linalg.svdvals`` is not capturable.  All N seeds' ``W_in`` grads are
    batched into a single ``[m, N, d_model, d_mlp]`` tensor so one SVD call
    covers the whole window — cheaper than N separate calls.

    A non-finite gradient window (e.g. StableMax early training) is handled per
    seed (NaN erank); any other failure propagates via ``flush_future.result()``
    so a lost metrics window fails the run loudly.

    Args:
        fft_writers: Per-seed FFT scalars file handles.
        trackers: Per-seed frequency identity trackers.
        dom_store: Storage for dominant frequencies (mutated).
        pr_store: Storage for power ratios (mutated).
        spec_store: Storage for full spectra (mutated).
        spec_steps: Steps of stored spectra (mutated).
        frames_cpu: CPU array [n_frames, N, d_mlp, F] of power spectra.
        fft_steps: Training steps corresponding to frames.
        modulus: Task modulus.
        fft_every: FFT recording interval.
        step_to_test_acc: Per-seed test accuracy by step.
        erank_cpu: CPU array [n_frames, N, d_model, d_mlp] of W_in grads (or None).
        erank_steps: Steps for which W_in grads were captured.
        n_seeds: Number of seeds.
    """
    # No try/except here on purpose: this used to log-and-drop every exception, so a
    # failed FFT/erank flush silently lost that window's fft_scalars rows while the run still
    # reported success. The only expected failure (NaN grads, e.g. stablemax_ce early training)
    # is handled per seed below; anything else must surface via flush_future.result() and fail
    # the run, because a run with a missing metrics window is not analysable.
    erank_by_step: dict[int, npt.NDArray[Any]] = {}
    if erank_cpu is not None and len(erank_steps) > 0:
        grads_win = torch.from_numpy(erank_cpu).to(torch.float32)
        if torch.isfinite(grads_win).all():
            svals = torch.linalg.svdvals(grads_win).numpy()  # [m, N, min(d_model,d_mlp)]
            for mi, st_ in enumerate(erank_steps):
                erank_by_step[st_] = np.array([_effective_rank(svals[mi, s]) for s in range(n_seeds)], dtype=np.float64)
        else:
            # Non-finite gradient window (e.g. NaN grads from stablemax_ce early training).
            # Fall back to per-seed SVD; NaN erank for a seed with non-finite grads, so one
            # diverging seed keeps the other seeds' erank instead of failing the whole window.
            for mi, st_ in enumerate(erank_steps):
                row = np.full(n_seeds, np.nan, dtype=np.float64)
                for s in range(n_seeds):
                    if torch.isfinite(grads_win[mi, s]).all():
                        row[s] = _effective_rank(torch.linalg.svdvals(grads_win[mi, s]).numpy())
                erank_by_step[st_] = row

    _flush_fft(
        fft_writers,
        trackers,
        dom_store,
        pr_store,
        spec_store,
        spec_steps,
        frames_cpu,
        fft_steps,
        modulus,
        fft_every,
        step_to_test_acc,
        erank_by_step,
    )


def _flush_fft(
    fft_writers: list[IO[str]],
    trackers: list[FrequencyIdentityTracker],
    dom_store: list[list[npt.NDArray[Any]]],
    pr_store: list[list[npt.NDArray[Any]]],
    spec_store: list[list[npt.NDArray[Any]]],
    spec_steps: list[int],
    frames_cpu: npt.NDArray[Any],
    fft_steps: list[int],
    modulus: int,
    fft_every: int,
    step_to_test_acc: dict[int, npt.NDArray[Any]],
    erank_by_step: dict[int, npt.NDArray[Any]],
) -> None:
    """Process FFT frames to generate per-seed fft_scalars.jsonl and identity blobs.

    Args:
        fft_writers: Per-seed FFT scalars file handles.
        trackers: Per-seed frequency identity trackers.
        dom_store: Storage for dominant frequencies (mutated).
        pr_store: Storage for power ratios (mutated).
        spec_store: Storage for full spectra (mutated).
        spec_steps: Steps of stored spectra (mutated).
        frames_cpu: CPU array [n_frames, N, d_mlp, F] of power spectra.
        fft_steps: Training steps corresponding to frames.
        modulus: Task modulus.
        fft_every: FFT recording interval.
        step_to_test_acc: Per-seed test accuracy by step.
        erank_by_step: Effective rank per step (from SVD, or empty).
    """
    n_seeds = frames_cpu.shape[1]
    for fi, step in enumerate(fft_steps):
        erank = erank_by_step.get(step)  # [N] or None
        acc = step_to_test_acc.get(step)  # [N] or None
        thin = (step // fft_every) % _SPECTRUM_THIN == 0  # matches the W_in-grad snapshot cadence
        for s in range(n_seeds):
            state = frequency_state_from_spectrum(step, frames_cpu[fi, s].astype(np.float32), modulus)
            fm = trackers[s].update(step, state)
            dom_store[s].append(state.dominant_freq.astype(np.int16))
            pr_store[s].append(state.power_ratio.astype(np.float16))
            er = float(erank[s]) if erank is not None else None
            ta = float(acc[s]) if acc is not None else None
            row = FftScalarsRow.from_freq_metrics(step, fm, test_acc=ta, grad_effective_rank=er)
            fft_writers[s].write(row.model_dump_json() + "\n")
            if thin:
                spec_store[s].append(frames_cpu[fi, s].astype(np.float16))
        if thin:
            spec_steps.append(step)
    for w in fft_writers:
        w.flush()


_PHASE_NAMES = ("INIT", "MEMORIZING", "MEMORIZED", "GROKKING", "GROKKED")


def _write_seed_checkpoints(
    vst: VecState, cfg: ExperimentConfig, step: int, ckpt_dirs: list[Path], n_seeds: int
) -> None:
    """Write one gzip checkpoint per seed. Called after torch.cuda.synchronize().

    The payload schema matches ``CheckpointPayload`` in ``grokking.checkpointing``
    (the dict that ``load_checkpoint``/``_torch_load`` round-trip) so the standard
    resume/analysis loaders read it. No optimizer/rng/tracker/fsm state is stored —
    the vectorized runtime does not support resume, and analysis only needs
    ``model_state`` + ``step`` + ``phase``. Mirrors ``vec_adj._write_seed_checkpoints``.
    """
    params_cpu = {name: vst.params[name].cpu() for name in vst.params}
    phase_codes = vst.fsm.phase_code.cpu().tolist()
    config_json = cfg.to_json()
    for s in range(n_seeds):
        # Clamp both ends: a negative phase_code (FSM corruption) would otherwise
        # index _PHASE_NAMES[-1] = "GROKKED" and mislabel the most-corrupt state.
        phase_idx = max(0, min(round(float(phase_codes[s])), len(_PHASE_NAMES) - 1))
        payload: dict[str, Any] = {
            "step": step,
            # clone: a view would make torch.save write the whole N-seed storage.
            "model_state": {name: params_cpu[name][s].clone() for name in params_cpu},
            "optimizer_state": {},
            "rng_state": {},
            "experiment_id": cfg.experiment_id,
            "config_json": config_json,
            "phase": _PHASE_NAMES[phase_idx],
            "tracker_state": {},
            "fsm_state": {},
        }
        ckpt_path = ckpt_dirs[s] / f"step_{step:08d}.pt"
        tmp = ckpt_path.with_suffix(".tmp")
        buf = io.BytesIO()
        torch.save(payload, buf)
        tmp.write_bytes(gzip.compress(buf.getvalue(), compresslevel=1))
        os.replace(tmp, ckpt_path)


def _replay_loop(
    vst: VecState,
    graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph | None],
    cfg: ExperimentConfig,
    out_dir: Path,
    resume: ResumeState | None = None,
) -> list[FrequencyIdentityTracker]:
    """Replay captured CUDA graphs with async metric and FFT I/O.

    Minimal syncs: only at flush boundaries and end. Per-step: replay one graph
    and optionally async-copy metrics or FFT frames. At each flush: weight
    statistics, FFT processing, and per-seed output writes.

    The FFT and effective-rank ring buffers are CPU-pinned so async D2H copies
    (``non_blocking=True``) overlap with subsequent graph replay; the copies must
    complete before the ring buffer is re-used at the next flush boundary, which
    is guaranteed by the preceding ``torch.cuda.synchronize()``.

    The background ``ThreadPoolExecutor`` (1 worker) runs FFT processing and
    fft_scalars.jsonl writes concurrently with the GPU.  ``flush_future.result()``
    is called before submitting the next window to prevent the previous window's
    shared objects (``trackers``, ``dom_store``, etc.) from being mutated
    concurrently.

    Args:
        vst: Vectorized training state.
        graphs: Tuple of (full_graph, light_graph).
        cfg: Experiment configuration.
        out_dir: Root output directory.
        resume: Saved state already restored into ``vst`` by the caller; the loop starts at
            ``resume.step`` and the trackers continue from it.

    Returns:
        The per-seed FrequencyIdentityTrackers, for the caller's resume-state dump.
    """
    g_full, g_light = graphs
    total_steps = cfg.training.total_steps
    # A resumed run replays only steps resume.step..total_steps-1 into a NEW out_dir; row
    # labels stay absolute so analysis can concatenate the two runs.
    start_step = 0 if resume is None else resume.step
    if start_step >= total_steps:
        raise ValueError(f"resume step {start_step} >= total_steps {total_steps}: nothing to run")
    metrics_every = cfg.logging.metrics_every
    fft_every = cfg.logging.sparse_fft_every
    ckpt_every = cfg.logging.ckpt_every
    n_seeds = vst.n_seeds

    ckpt_dirs = [out_dir / f"seed_{s}" / "checkpoints" for s in range(n_seeds)]
    for d in ckpt_dirs:
        d.mkdir(parents=True, exist_ok=True)

    writers = _open_writers(out_dir, n_seeds)
    fft_writers = _open_fft_writers(out_dir, n_seeds)
    d_mlp = int(vst.fft_flat.shape[1])
    trackers = [FrequencyIdentityTracker(d_mlp=d_mlp, modulus=vst.modulus) for _ in range(n_seeds)]
    if resume is not None:
        for tracker, tracker_state in zip(trackers, resume.trackers, strict=True):
            tracker.load_state_dict(tracker_state)
    dom_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n_seeds)]
    pr_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n_seeds)]
    spec_store: list[list[npt.NDArray[Any]]] = [[] for _ in range(n_seeds)]  # thinned full spectra
    spec_steps: list[int] = []  # steps for the thinned spectra (shared across seeds)
    all_fft_steps: list[int] = []
    test_acc_idx = _FIELD_IDX["test_acc"]

    window_cap = int(vst.fft_host.shape[0])
    erank_cap = int(vst.erank_host.shape[0])
    row_steps: list[int] = []
    row_idx = 0
    flushed = 0
    fft_local = 0  # slot in the pinned FFT ring buffer for the current flush window
    erank_local = 0  # slot in the pinned W_in-grad ring buffer for the current window
    window_steps: list[int] = []  # FFT steps recorded in the current window
    erank_steps: list[int] = []  # steps whose W_in grad was snapshotted this window
    executor = ThreadPoolExecutor(max_workers=1)
    flush_future: Future[None] | None = None
    t0 = time.monotonic()
    try:
        for step in range(start_step, total_steps):
            # Same cadence and 0-based row labels as cudagraph_trainer._replay_loop.
            if g_light is None or step % metrics_every == 0 or step == total_steps - 1:
                g_full.replay()
                vst.metrics_storage[row_idx].copy_(vst.static_row)  # async D2D
                row_steps.append(step)
                row_idx += 1
                # sparse_fft_every is a multiple of metrics_every (config-checked),
                # so every FFT step is a full-graph step with a fresh fft_flat.
                if step % fft_every == 0 and fft_local < window_cap:
                    vst.fft_host[fft_local].copy_(vst.fft_flat, non_blocking=True)  # async D2H
                    window_steps.append(step)
                    fft_local += 1
                    # Snapshot W_in grad for the eager effective-rank SVD on the
                    # thinned subset (matches the spectrum thinning cadence).
                    if (step // fft_every) % _SPECTRUM_THIN == 0 and erank_local < erank_cap:
                        assert vst.grad_W_in_ref is not None  # set at capture time
                        vst.erank_host[erank_local].copy_(vst.grad_W_in_ref, non_blocking=True)  # async D2H
                        erank_steps.append(step)
                        erank_local += 1
            else:
                g_light.replay()

            if (step + 1) % ckpt_every == 0:
                torch.cuda.synchronize()
                _write_seed_checkpoints(vst, cfg, step + 1, ckpt_dirs, n_seeds)

            if (step + 1) % _FLUSH_EVERY == 0 or step == total_steps - 1:
                torch.cuda.synchronize()  # in-loop sync (also at ckpt boundary above)
                chunk = vst.metrics_storage[flushed:row_idx].cpu()
                _write_chunk(writers, chunk, row_steps[flushed:row_idx])

                # Per-seed test_acc for the FFT rows, from the same chunk.
                step_to_test_acc: dict[int, npt.NDArray[Any]] = {}
                for r, st_ in enumerate(row_steps[flushed:row_idx]):
                    step_to_test_acc[st_] = chunk[r, :, test_acc_idx].numpy()
                flushed = row_idx

                # Wait for previous background flush before touching ring buffers or
                # shared stores — ensures trackers/writers are settled.
                if flush_future is not None:
                    flush_future.result()

                if fft_local > 0:
                    # Copy ring buffer data before resetting indices so the background
                    # thread has its own array and the main thread can reuse the slots.
                    erank_cpu = vst.erank_host[:erank_local].numpy().copy() if erank_local > 0 else None
                    erank_steps_snap = list(erank_steps)
                    frames_cpu = vst.fft_host[:fft_local].numpy().copy()
                    window_steps_snap = list(window_steps)
                    all_fft_steps.extend(window_steps)
                    flush_future = executor.submit(
                        _async_flush_work,
                        fft_writers,
                        trackers,
                        dom_store,
                        pr_store,
                        spec_store,
                        spec_steps,
                        frames_cpu,
                        window_steps_snap,
                        vst.modulus,
                        fft_every,
                        step_to_test_acc,
                        erank_cpu,
                        erank_steps_snap,
                        n_seeds,
                    )

                window_steps = []
                fft_local = 0
                erank_steps = []
                erank_local = 0

                rate = (step + 1 - start_step) / (time.monotonic() - t0)
                print(f"[step {step + 1:6d}/{total_steps}]  {rate:.0f} steps/s")
    finally:
        if flush_future is not None:
            flush_future.result()
        executor.shutdown(wait=False)
        for w in writers:
            w.close()
        for w in fft_writers:
            w.close()

    # Per-seed fft_identity.npz (dense dominant_freq + power_ratio) and the
    # thinned fft_spectrum.npz (full [d_mlp, F] spectrum every _SPECTRUM_THIN
    # frames) — the exact pair convert_fft_blobs writes for single-seed runs.
    steps_arr = np.asarray(all_fft_steps, dtype=np.int32)
    spec_steps_arr = np.asarray(spec_steps, dtype=np.int32)
    n_freqs = int(vst.fft_flat.shape[2])
    for s in range(n_seeds):
        dom = np.stack(dom_store[s]) if dom_store[s] else np.zeros((0, d_mlp), dtype=np.int16)
        pr = np.stack(pr_store[s]) if pr_store[s] else np.zeros((0, d_mlp), dtype=np.float16)
        fft_dir = out_dir / f"seed_{s}" / "metrics" / "fft"
        np.savez_compressed(fft_dir / "fft_identity.npz", steps=steps_arr, dominant_freq=dom, power_ratio=pr)
        spec = np.stack(spec_store[s]) if spec_store[s] else np.zeros((0, d_mlp, n_freqs), dtype=np.float16)
        np.savez_compressed(fft_dir / "fft_spectrum.npz", steps=spec_steps_arr, spectrum=spec)
    return trackers


# ── Entry point ────────────────────────────────────────────────────────────────


def train_vectorized(
    cfg: ExperimentConfig,
    n_seeds: int,
    device_index: int,
    out_dir: Path,
    seeds: list[int] | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Train N seeds in parallel via vmap over CUDA graphs.

    Initializes N models, builds batched state, captures graphs, and replays them.
    Writes per-seed metrics to seed_N/metrics/scalars.jsonl and FFT data to
    seed_N/metrics/fft/.

    Args:
        cfg: Experiment configuration.
        n_seeds: Number of seeds to train in parallel.
        device_index: CUDA device index.
        out_dir: Root output directory.
        seeds: Explicit seed list (defaults to range(n_seeds) if None).
        resume_from: ``resume_state.pt`` of an earlier run of the same seeds; training
            continues from its step (``cfg.training.total_steps`` is the new absolute target).

    Returns:
        Dictionary with timing metrics per phase.

    ``seeds`` (the actual seed values, len == n_seeds) sets the per-slot model
    initialization; the runner passes cfg.seeds so slot k is init'd exactly like
    the single-seed runtime's seed-k run. Defaults to range(n_seeds).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{device_index}"
    torch.cuda.set_device(device_index)
    timings: dict[str, Any] = {}

    t = time.monotonic()
    vst = build_vec_state(cfg, n_seeds, device, seeds=seeds)
    timings["setup_s"] = round(time.monotonic() - t, 3)
    print(f"[setup]   {n_seeds} seeds on {device}  ({timings['setup_s']:.2f}s)")

    t = time.monotonic()
    graphs = capture_graphs(vst, cfg)
    torch.cuda.synchronize()
    timings["capture_s"] = round(time.monotonic() - t, 3)
    print(f"[capture] full + light graphs  ({timings['capture_s']:.2f}s)")

    run_seeds = list(range(n_seeds)) if seeds is None else list(seeds)
    resume = None if resume_from is None else load_resume_state(resume_from)
    if resume is not None:
        if resume.seeds != run_seeds:
            raise ValueError(f"resume seeds {resume.seeds} != run seeds {run_seeds}")
        # After capture: copy_ into the captured tensors keeps their graph addresses.
        restore_device_state(vst, resume)

    t = time.monotonic()
    trackers = _replay_loop(vst, graphs, cfg, out_dir, resume)
    timings["replay_s"] = round(time.monotonic() - t, 3)
    start_step = 0 if resume is None else resume.step
    sps = (cfg.training.total_steps - start_step) / max(timings["replay_s"], 1e-9)
    timings["steps_per_s"] = round(sps, 1)
    timings["seed_steps_per_s"] = round(sps * n_seeds, 1)
    print(
        f"[train]   {cfg.training.total_steps} steps × {n_seeds} seeds  "
        f"in {timings['replay_s']:.1f}s  ({sps:.0f} steps/s, "
        f"{sps * n_seeds:.0f} seed-steps/s)"
    )

    # Dump after the loop (its last flush already synchronized) and after replay_s was
    # taken: no host work inside the graph run, and the throughput numbers exclude the dump.
    save_resume_state(
        out_dir / "resume_state.pt",
        vst,
        trackers,
        (cfg.training.total_steps, run_seeds, cfg.model_dump_json()),
    )
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    return timings


# ### CHANGE_ALLOWED ###
# <<< source
