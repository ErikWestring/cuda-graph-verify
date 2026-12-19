"""CUDA-graph trainer, run side, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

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
from cgeval.adapters.source_config import ExperimentConfig

# >>> source src/grokking/runtimes/cudagraph/trainer.py:45-247 @1db9f078
# Long-run cadence (beyond cfg.logging.long_run_step, checkpoints and sparse
# FFT widen so a 200K-step run stays bounded in disk and frames) is configured
# via cfg.logging: long_run_step, fft_every_long, ckpt_every_long.
# Dense window tail when the spike is disabled (with the spike enabled, the
# spike's own end_phase_extra_steps bounds the transition window instead).
FFT_TAIL_DEFAULT = 500


# ### CHANGE_PROHIBITED: CUDA-graph training loop — forward, backward, and optimizer step ###
def save_native_checkpoint(path: Path, st: GraphState, step: int, cfg: ExperimentConfig) -> None:
    """Atomic write: .tmp -> rename. Same payload keys as the old trainer."""
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "model_state": st.model.state_dict(),
            "optimizer_state": st.optimizer.state_dict(),
            "config": json.loads(cfg.to_json()),
        },
        tmp,
    )
    tmp.rename(path)


def write_scalars_jsonl(path: Path, metrics_cpu: torch.Tensor, steps: list[int]) -> None:
    """One row per *metrics* step. With metrics_every > 1 the rows are sparse
    (every metrics_every-th step plus dense windows) — the same shape the
    production runner produces at its scalar_every cadence, so the converter
    and all downstream analyses handle the gaps already."""
    with path.open("w") as f:
        for step in steps:
            row = metrics_cpu[step].tolist()
            f.write(json.dumps({"step": step, **dict(zip(FIELD_NAMES, row))}) + "\n")


def save_fft(path: Path, fft_cpu: torch.Tensor, fft_steps: list[int], cfg: ExperimentConfig) -> None:
    torch.save(
        {
            "fft": fft_cpu,  # [n_frames, d_mlp, n_freqs]
            "steps": fft_steps,
            "d_mlp": cfg.model.d_mlp,
            "n_freqs": cfg.task.modulus // 2 + 1,
            "modulus": cfg.task.modulus,
        },
        path,
    )


@dataclass
class _ReplayProgress:
    """Mutable cadence state for the replay loop."""

    fft_steps_log: list[int]
    scalar_steps: list[int]
    fft_idx: int = 0
    fft_every_cur: int = 1
    dense_off: bool = False
    past_long_step: bool = False
    grok_step: int | None = None  # first ckpt-boundary step with sustained GROKKED
    spike_on: bool = False


def _on_checkpoint_boundary(st: GraphState, cfg: ExperimentConfig, prog: _ReplayProgress, step: int) -> None:
    """Runs after the sync at each checkpoint boundary; reads synced metrics only."""
    fft_tail = cfg.schedule.wd_spike.end_phase_extra_steps if cfg.schedule.wd_spike.enabled else FFT_TAIL_DEFAULT
    # Dense FFT window: stay dense until *sustained* GROKKED (in-graph FSM phase
    # index 4 — not an instantaneous test_acc crossing) + tail steps.
    if not prog.dense_off:
        if prog.grok_step is None and st.metrics_storage[step, PHASE_CODE_IDX].item() >= 4.0:
            prog.grok_step = step
        past_grok = prog.grok_step is not None and (step - prog.grok_step) >= fft_tail
        if past_grok or prog.fft_idx >= DENSE_FRAME_CAP:
            prog.dense_off = True
            prog.fft_every_cur = cfg.logging.sparse_fft_every
            why = f"grokked+{fft_tail}" if past_grok else "dense-frame cap"
            print(f"[fft]     dense window closed at step {step + 1} ({why})")

    lg = cfg.logging
    if not prog.past_long_step and step + 1 >= lg.long_run_step and cfg.training.total_steps > lg.long_run_step:
        prog.past_long_step = True
        if prog.dense_off:
            prog.fft_every_cur = lg.fft_every_long
        print(f"[long-run] step {step + 1}: FFT -> every {lg.fft_every_long}, ckpt -> every {lg.ckpt_every_long}")

    if st.spike_enabled:
        wd_mult = st.metrics_storage[step, WD_MULT_IDX].item()
        if (wd_mult > 1.0) != prog.spike_on:
            prog.spike_on = wd_mult > 1.0
            state = "ENGAGED" if prog.spike_on else "released -> 1x"
            print(f"[wd-spike] step {step + 1:5d}  wd_mult={wd_mult:.1f}  ({state})")


def _is_metrics_step(
    step: int, ckpt_every: int, total_steps: int, cfg: ExperimentConfig, prog: _ReplayProgress
) -> bool:
    """Host-side choice between the full and light graph for this step.

    Full graph runs when its outputs are actually consumed:
      - the FFT-dense window is open (per-step FFT through the transition, the
        runtime's reason to exist) — also covers per-step scalars there;
      - inside dense_mem_window (per-step scalars for the memorization onset);
      - on the metrics_every cadence (the steady-state sampling rate);
      - at checkpoint boundaries: _on_checkpoint_boundary reads this step's
        synced phase_code/wd_mult, so the row must exist;
      - at the final step: seed_result.json's final metrics come from the last row.
    Everything else replays the light graph. Pure step-index arithmetic — no
    tensor reads, no syncs.
    """
    if not prog.dense_off or step < cfg.logging.dense_mem_window:
        return True
    if step % cfg.logging.metrics_every == 0:
        return True
    return (step + 1) % ckpt_every == 0 or step == total_steps - 1


def _replay_loop(
    st: GraphState,
    cfg: ExperimentConfig,
    graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph | None],
    out_dir: Path,
) -> _ReplayProgress:
    g_full, g_light = graphs
    total_steps = cfg.training.total_steps
    ckpt_every = cfg.logging.ckpt_every
    prog = _ReplayProgress(fft_steps_log=[], scalar_steps=[])
    t0 = time.monotonic()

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
            torch.cuda.synchronize()  # the only in-loop sync
            ckpt = out_dir / f"checkpoint_{step + 1}.pt"
            save_native_checkpoint(ckpt, st, step + 1, cfg)
            rate = (step + 1) / (time.monotonic() - t0)
            print(f"[ckpt]    step {step + 1:5d}  ->  {ckpt.name}  ({rate:.0f} steps/s)")
            _on_checkpoint_boundary(st, cfg, prog, step)
            if prog.past_long_step:
                ckpt_every = cfg.logging.ckpt_every_long

    torch.cuda.synchronize()
    return prog


def train_cudagraph(cfg: ExperimentConfig, seed: int, device_index: int, out_dir: Path) -> dict[str, Any]:
    """Run one seed fully on-GPU; write native staging output; return timings (s)."""
    validate_config_for_cudagraph(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device_index)
    timings: dict[str, Any] = {}

    t = time.monotonic()
    st = build_state(cfg, seed, f"cuda:{device_index}")
    timings["setup_s"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    warmup_and_restore(st)
    timings["warmup_s"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    g_full = capture_graph(st)
    # Light graph only exists when the cadence makes it reachable; capture order
    # matters (pool sharing + grad-buffer invariants — see capture_train_graph).
    g_light = capture_train_graph(st, g_full.pool()) if cfg.logging.metrics_every > 1 else None
    torch.cuda.synchronize()
    timings["capture_s"] = round(time.monotonic() - t, 3)

    spike = cfg.schedule.wd_spike
    if spike.enabled:
        print(
            f"[wd-spike] x{spike.multiplier:g} in [MEMORIZED, GROKKED+{spike.end_phase_extra_steps}] "
            f"(graph FSM, cadence-exact vs production)"
        )

    t = time.monotonic()
    prog = _replay_loop(st, cfg, (g_full, g_light), out_dir)
    timings["replay_s"] = round(time.monotonic() - t, 3)
    steps_per_s = cfg.training.total_steps / max(timings["replay_s"], 1e-9)
    print(f"[train]   {cfg.training.total_steps} steps in {timings['replay_s']:.1f}s ({steps_per_s:.0f} steps/s)")

    t = time.monotonic()
    metrics_cpu = st.metrics_storage.cpu()
    write_scalars_jsonl(out_dir / "scalars.jsonl", metrics_cpu, prog.scalar_steps)
    timings["scalars_s"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    n_frames = len(prog.fft_steps_log)
    save_fft(out_dir / "fft.pt", st.fft_storage[:n_frames].cpu(), prog.fft_steps_log, cfg)
    timings["fft_save_s"] = round(time.monotonic() - t, 3)

    timings["steps_per_s"] = round(steps_per_s, 1)
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[timings] {timings}")
    return timings
# <<< source
