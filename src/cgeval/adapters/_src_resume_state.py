"""Vectorized resume state, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict, cast

import torch

from cgeval.core._src_spectral_rows import FrequencyTrackerState
from cgeval.core._src_tracker import FrequencyIdentityTracker

# >>> source src/grokking/runtimes/cudagraph/resume_state.py:27-147 @1db9f078
__all__ = [
    "ResumableState",
    "ResumeState",
    "load_resume_state",
    "restore_device_state",
    "save_resume_state",
    "write_resume_state",
]

_FORMAT = 1
_GROUPS = ("params", "m", "v", "mem_grad")


class _Payload(TypedDict):
    format: int
    step: int
    seeds: list[int]
    config_json: str
    device: dict[str, torch.Tensor]
    trackers: list[FrequencyTrackerState]


class ResumableState(Protocol):
    """What is saved/restored: ``VecState`` and ``vec_adj.AdjState`` both satisfy it."""

    @property
    def params(self) -> dict[str, torch.Tensor]: ...
    @property
    def m(self) -> dict[str, torch.Tensor]: ...
    @property
    def v(self) -> dict[str, torch.Tensor]: ...
    @property
    def mem_grad(self) -> dict[str, torch.Tensor]: ...
    @property
    def step_t(self) -> torch.Tensor: ...
    @property
    def fsm(self) -> object: ...


@dataclass(frozen=True)
class ResumeState:
    step: int
    seeds: list[int]
    config_json: str
    device: dict[str, torch.Tensor]  # flat "<group>.<name>" / "step_t" / "fsm.<attr>" -> CPU tensor
    trackers: list[FrequencyTrackerState]


def _device_tensors(vst: ResumableState) -> dict[str, torch.Tensor]:
    flat: dict[str, torch.Tensor] = {"step_t": vst.step_t}
    for group in _GROUPS:
        for name, t in getattr(vst, group).items():
            flat[f"{group}.{name}"] = t
    # Every tensor attribute, so an FSM field added later is saved without touching this module.
    for attr, val in vars(vst.fsm).items():
        if isinstance(val, torch.Tensor):
            flat[f"fsm.{attr}"] = val
    return flat


def save_resume_state(
    path: Path,
    vst: ResumableState,
    trackers: list[FrequencyIdentityTracker],
    meta: tuple[int, list[int], str],
) -> None:
    """Write ``path`` atomically. ``meta`` = (completed steps, seeds, cfg JSON). Caller syncs."""
    step, seeds, config_json = meta
    if len(trackers) != len(seeds):
        raise ValueError(f"{len(trackers)} trackers for {len(seeds)} seeds")
    device = {k: t.detach().cpu().clone() for k, t in _device_tensors(vst).items()}
    write_resume_state(path, ResumeState(step, list(seeds), config_json, device, [t.state_dict() for t in trackers]))


def write_resume_state(path: Path, state: ResumeState) -> None:
    """Write ``state`` atomically. Lets a driver edit a loaded state between segments (E2 W_E
    ablation) without touching the graph trainers."""
    payload: _Payload = {
        "format": _FORMAT,
        "step": state.step,
        "seeds": list(state.seeds),
        "config_json": state.config_json,
        "device": state.device,
        "trackers": state.trackers,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)


def load_resume_state(path: Path) -> ResumeState:
    # weights_only=False: tracker state holds numpy arrays and sets; the file is our own output.
    raw: object = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: not a resume state (got {type(raw).__name__})")
    payload = cast(_Payload, raw)
    if payload.get("format") != _FORMAT:
        raise ValueError(f"{path}: not a format-{_FORMAT} resume state")
    return ResumeState(
        step=payload["step"],
        seeds=payload["seeds"],
        config_json=payload["config_json"],
        device=payload["device"],
        trackers=payload["trackers"],
    )


def restore_device_state(vst: ResumableState, state: ResumeState) -> None:
    """Copy ``state.device`` in place into ``vst``; any key or shape mismatch raises."""
    live = _device_tensors(vst)
    missing, extra = sorted(live.keys() - state.device.keys()), sorted(state.device.keys() - live.keys())
    if missing or extra:
        raise ValueError(f"resume state keys differ: missing {missing}, unexpected {extra}")
    bad = [k for k, t in live.items() if t.shape != state.device[k].shape]
    if bad:
        raise ValueError(f"resume state shape mismatch for {bad}")
    with torch.no_grad():
        for k, t in live.items():
            t.copy_(state.device[k])
# <<< source
