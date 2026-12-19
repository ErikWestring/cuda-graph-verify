"""The golden CPU trajectory: a 5-step run at fixed seeds, every metric row of every step.

``python tests/unit/golden_trajectory.py`` regenerates the fixture
``tests/fixtures/golden_trajectory_<lane>.json`` after an intended numeric change (review the new
arrays before committing them). ``test_golden_trajectory`` replays the run and asserts the arrays
bit for bit on the machine that wrote it (``golden_trajectory_<lane>.machine.json``). Float32 CPU
kernels differ across CPU models and torch builds, so another machine is held to a tolerance.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from cgeval.adapters.backends.eager import EagerBackend
from cgeval.app.api import NANDA_SPEC
from cgeval.core.ports import BackendName, MemorySink, RunResult, TrainerBackend
from cgeval.core.spec import OptimSpec, RunSpec

type BackendFactory = Callable[[BackendName, RunSpec, int], TrainerBackend]

__all__ = [
    "GOLDEN_LANES",
    "golden_machine",
    "golden_run",
    "golden_values",
    "load_golden",
    "machine_key",
]

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GOLDEN_LANES: tuple[BackendName, ...] = (BackendName.CPU,)  # the CPU-capable lanes
_SEEDS = (0, 1)
_SPLIT_SEED = 500
_SPEC = RunSpec(
    model=NANDA_SPEC.model,
    optim=OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    train_fraction=0.3,
    n_steps=5,
    metrics_every_steps=1,
    flush_every_steps=5,
)


def golden_run(build: BackendFactory, lane: BackendName) -> RunResult:
    """The fixed run of ``lane`` on the backend ``build`` makes (eager or cudagraph)."""
    return build(lane, _SPEC, _SPLIT_SEED).train(_SEEDS, MemorySink())


def golden_values(lane: BackendName) -> NDArray[np.float32]:
    """``values[seed, step, MetricName]`` of the fixed run on ``lane``."""
    return golden_run(EagerBackend, lane).metrics.values


def _path(lane: BackendName) -> Path:
    return FIXTURES / f"golden_trajectory_{lane.value}.json"


def _machine_path(lane: BackendName) -> Path:
    return FIXTURES / f"golden_trajectory_{lane.value}.machine.json"


def machine_key() -> dict[str, str]:
    """What decides the CPU float32 bits: the CPU model, its kernel ISA and the torch build."""
    model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        names = [ln for ln in cpuinfo.read_text().splitlines() if ln.startswith("model name")]
        model = names[0].split(":", maxsplit=1)[1].strip() if names else model
    return {
        "cpu_model": model,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch": torch.__version__,
    }


def golden_machine(lane: BackendName) -> dict[str, str]:
    """The ``machine_key`` of the machine that wrote ``lane``'s fixture."""
    key: dict[str, str] = json.loads(_machine_path(lane).read_text())
    return key


def load_golden(lane: BackendName) -> NDArray[np.float32]:
    """The committed values of ``lane``; the JSON holds each float32 as its uint32 bit pattern."""
    bits = np.array(json.loads(_path(lane).read_text()), dtype=np.uint32)
    return bits.view(np.float32)


def regenerate() -> None:
    """Write one fixture per golden lane (bit patterns, so the text round-trip is exact)."""
    FIXTURES.mkdir(exist_ok=True)
    for lane in GOLDEN_LANES:
        bits = golden_values(lane).view(np.uint32)
        _path(lane).write_text(json.dumps(bits.tolist()) + "\n")
        _machine_path(lane).write_text(json.dumps(machine_key(), indent=2) + "\n")


if __name__ == "__main__":
    regenerate()
