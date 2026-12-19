"""The one port stages depend on: ``TrainerBackend``, its value types and ``BitwisePair``."""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema
from torch import Tensor

from cgeval.core.arithmetic import ArithmeticKey
from cgeval.core.errors import CrossArithmeticError
from cgeval.core.metrics import MetricName
from cgeval.core.numerics.ulp import FirstDifference, UlpHistogram, ulp_distance

__all__ = [
    "BackendName",
    "BitParts",
    "BitwisePair",
    "Capabilities",
    "CheckpointPolicy",
    "MemorySink",
    "MetricSink",
    "MetricWindow",
    "PartDistance",
    "Role",
    "RunResult",
    "StepProbe",
    "TrainState",
    "TrainerBackend",
]


_LANE_NAME = re.compile(r"[a-z][a-z0-9_]*")
_KNOWN_LANES: dict[str, "BackendName"] = {}
_BUILTIN_LANES: tuple[str, ...] = (
    "cpu",
    "eager_gpu",
    "eager_fused",
    "compile_max_autotune",
    "compile_reduce_overhead",
    "eager_gpu_tf32",
    "cudagraph",
    "cudagraph_async",
    "cudagraph_tf32",
    "vectorized",
)


class _LaneMeta(type):
    def __iter__(cls) -> Iterator["BackendName"]:
        return iter(tuple(_KNOWN_LANES.values()))


class BackendName(str, metaclass=_LaneMeta):
    """A backend name: lowercase letters, digits and underscores, interned so ``is`` compares.

    The built-in lanes are class constants (``BackendName.CPU``); a user backend is created by
    ``BackendName("my_lane")``. Iterating the class lists every backend created so far.
    """

    CPU: ClassVar["BackendName"]
    EAGER_GPU: ClassVar["BackendName"]
    EAGER_FUSED: ClassVar["BackendName"]
    COMPILE_MAX_AUTOTUNE: ClassVar["BackendName"]
    COMPILE_REDUCE_OVERHEAD: ClassVar["BackendName"]
    EAGER_GPU_TF32: ClassVar["BackendName"]
    CUDAGRAPH: ClassVar["BackendName"]
    CUDAGRAPH_ASYNC: ClassVar["BackendName"]
    CUDAGRAPH_TF32: ClassVar["BackendName"]
    VECTORIZED: ClassVar["BackendName"]

    def __new__(cls, value: str) -> "BackendName":
        """Return the interned name; raise ``ValueError`` if it is malformed."""
        known = _KNOWN_LANES.get(value)
        if known is not None:
            return known
        if not _LANE_NAME.fullmatch(value):
            raise ValueError(f"backend name {value!r} must match {_LANE_NAME.pattern}")
        lane = super().__new__(cls, value)
        _KNOWN_LANES[value] = lane
        return lane

    @property
    def value(self) -> str:
        """The plain string, for output and JSON."""
        return str.__str__(self)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Validate a plain string against the name pattern and intern it."""
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(pattern=_LANE_NAME.pattern),
            serialization=core_schema.to_string_ser_schema(),
        )


for _name in _BUILTIN_LANES:
    setattr(BackendName, _name.upper(), BackendName(_name))


class Role(Enum):
    """What a backend is for; decides which stages apply to it."""

    REFERENCE = "reference"
    UNDER_TEST = "under_test"
    COMPARATOR = "comparator"
    CHARACTERISED = "characterised"


@dataclass(frozen=True)
class CheckpointPolicy:
    """Where an eager lane saves its seeds and how often (wall clock) it does."""

    directory: Path
    every_s: float

    def __post_init__(self) -> None:
        """Reject a non-positive interval."""
        if self.every_s <= 0:
            raise ValueError(f"every_s must be > 0, got {self.every_s}")


@dataclass(frozen=True)
class Capabilities:
    """What a backend declares about itself."""

    arithmetic: ArithmeticKey
    role: Role
    n_seeds_max: int
    host_sync_every_k: int | None  # None = syncs every step
    # False when the probe rebuilds the gradient (not measured); S4 then skips grad.* tensors.
    grads_measured: bool = True


@dataclass(frozen=True)
class TrainState:
    """Parameters and AdamW moments at a step, as CPU tensors."""

    params: Mapping[str, Tensor]
    adam_m: Mapping[str, Tensor]
    adam_v: Mapping[str, Tensor]
    step: int


@dataclass(frozen=True)
class StepProbe:
    """One step from a given state, as CPU tensors."""

    loss: Tensor
    logits: Tensor
    grads: Mapping[str, Tensor]
    params_after: Mapping[str, Tensor]
    m_after: Mapping[str, Tensor]
    v_after: Mapping[str, Tensor]


@dataclass(frozen=True)
class MetricWindow:
    """Metric rows for some steps: ``values[seed, row, MetricName]``."""

    seeds: tuple[int, ...]
    steps: NDArray[np.int64]
    values: NDArray[np.float32]
    unrecorded: frozenset[MetricName] = frozenset()

    def __post_init__(self) -> None:
        """Reject mismatched axes, or a declared-unrecorded column that holds data."""
        expected = (len(self.seeds), len(self.steps), len(MetricName))
        if self.values.shape != expected:
            raise ValueError(f"values shape {self.values.shape} != {expected}")
        for metric in self.unrecorded:
            if not np.isnan(self.values[:, :, metric]).all():
                raise ValueError(f"{metric.name} is declared unrecorded but holds values")


class MetricSink(Protocol):
    """Receives metric windows as a run produces them."""

    def write(self, window: MetricWindow) -> None:
        """Accept one window."""
        ...

    def close(self) -> None:
        """Flush and release."""
        ...


@dataclass
class MemorySink:
    """Collects windows in memory; the sink used by tests and stages."""

    windows: list[MetricWindow] = field(default_factory=list[MetricWindow])

    def write(self, window: MetricWindow) -> None:
        """Keep the window."""
        self.windows.append(window)

    def close(self) -> None:
        """Nothing to release."""


@dataclass(frozen=True)
class RunResult:
    """Everything a stage needs from one training run."""

    backend: BackendName
    key: ArithmeticKey
    spec_digest: str
    seeds: tuple[int, ...]
    metrics: MetricWindow
    final_states: Mapping[int, TrainState]
    phases: NDArray[np.int64]
    wall_s: float
    setup_s: float = 0.0  # inside wall_s: graph capture, which is not stepping


class TrainerBackend(Protocol):
    """A way of running the training step; stages never see a concrete backend.

    A backend gets its ``RunSpec`` once, when it is built, so ``train`` and ``step_from`` share
    one spec and the spec has one source.
    """

    name: BackendName

    def capabilities(self) -> Capabilities:
        """Declare arithmetic, role and limits."""
        ...

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train every seed and stream metric windows to ``sink``."""
        ...

    def step_from(self, state: TrainState) -> StepProbe:
        """Run one step from ``state``."""
        ...


def _state_groups(state: TrainState) -> dict[str, Mapping[str, Tensor]]:
    return {"params": state.params, "adam_m": state.adam_m, "adam_v": state.adam_v}


@dataclass(frozen=True)
class PartDistance:
    """The worst ULP distance over one part of two runs, and where they first differ."""

    max_ulp: int
    first: FirstDifference | None

    @classmethod
    def worst(cls, hists: Iterator[UlpHistogram]) -> "PartDistance":
        """The largest distance over ``hists``; ``first`` from the first one that differs."""
        max_ulp, first = 0, None
        for hist in hists:
            max_ulp = max(max_ulp, hist.max_ulp)
            first = first or hist.first
        return cls(max_ulp, first)


@dataclass(frozen=True)
class BitParts:
    """``BitwisePair.compare_parts``: each part of two runs that bit parity covers."""

    metrics: PartDistance
    weights: PartDistance
    optimizer: PartDistance


@dataclass(frozen=True)
class BitwisePair:
    """Two runs of the same arithmetic; build only with ``of``."""

    left: RunResult
    right: RunResult

    @classmethod
    def of(cls, left: RunResult, right: RunResult) -> "BitwisePair":
        """Pair two runs, raising unless keys and spec digests are equal."""
        if left.key != right.key:
            raise CrossArithmeticError(f"bitwise compare across {left.key} and {right.key}")
        if left.spec_digest != right.spec_digest:
            raise CrossArithmeticError("bitwise compare across different specs")
        if left.seeds != right.seeds:
            raise CrossArithmeticError(
                f"bitwise compare across seeds {left.seeds} and {right.seeds}"
            )
        if not np.array_equal(left.metrics.steps, right.metrics.steps):
            raise CrossArithmeticError("bitwise compare across different metric step grids")
        return cls(left, right)

    def _first_state_difference(self) -> UlpHistogram | None:
        """The first final-state tensor (params, then AdamW moments, per seed) that differs."""
        hists = self._state_hists(("params", "adam_m", "adam_v"))
        return next((h for h in hists if not h.is_bitwise_equal), None)

    def _state_hists(self, groups: tuple[str, ...]) -> Iterator[UlpHistogram]:
        """One histogram per seed and final-state tensor of ``groups``, seed by seed."""
        for seed in self.left.seeds:
            a, b = self.left.final_states[seed], self.right.final_states[seed]
            for group in groups:
                rights = _state_groups(b)[group]
                for name, left in _state_groups(a)[group].items():
                    left32 = left.detach().cpu().to(torch.float32).numpy()
                    right32 = rights[name].detach().cpu().to(torch.float32).numpy()
                    yield UlpHistogram.from_arrays(
                        left32, right32, step=a.step, tensor=f"seed {seed} {group}.{name}"
                    )

    def compare_parts(self) -> "BitParts":
        """Metrics, final weights and AdamW moments compared apart, each over every seed."""
        metrics = self._compare_metrics()
        return BitParts(
            metrics=PartDistance(metrics.max_ulp, metrics.first),
            weights=PartDistance.worst(self._state_hists(("params",))),
            optimizer=PartDistance.worst(self._state_hists(("adam_m", "adam_v"))),
        )

    def compare(self) -> UlpHistogram:
        """ULP histogram over the metric windows, else over the first differing final state.

        The phase onsets come from the ``PHASE_CODE`` metric column, so the metric windows cover
        them. A difference only in a parameter or an AdamW moment, which the logged norms can
        hide, is reported with the seed and tensor in ``first``.
        """
        metrics = self._compare_metrics()
        if not metrics.is_bitwise_equal:
            return metrics
        return self._first_state_difference() or metrics

    def _compare_metrics(self) -> UlpHistogram:
        a, b = self.left.metrics, self.right.metrics
        # Skip a column a lane declares unrecorded, or one that is all NaN in both lanes; an
        # undeclared column that is all NaN in one lane only is a difference, not a gap.
        declared = np.zeros(len(MetricName), dtype=bool)
        declared[[int(m) for m in a.unrecorded | b.unrecorded]] = True
        both_nan = np.isnan(a.values).all(axis=(0, 1)) & np.isnan(b.values).all(axis=(0, 1))
        recorded = ~(declared | both_nan)
        left, right = a.values[:, :, recorded], b.values[:, :, recorded]
        hist = UlpHistogram.from_arrays(left, right, step=int(a.steps[0]), tensor="metrics")
        if hist.is_bitwise_equal:
            return hist
        # Earliest step first, then seed: ``first`` names where the two runs parted.
        row, seed, column = (int(i) for i in np.argwhere((left != right).swapaxes(0, 1))[0])
        metric = MetricName(int(np.flatnonzero(recorded)[column]))
        cell = (seed, row, column)
        first = FirstDifference(
            step=int(a.steps[row]),
            tensor=f"seed {self.left.seeds[seed]} metrics.{metric.name}",
            index=(seed, row, int(metric)),
            ulp=int(ulp_distance(left[cell][None], right[cell][None])[0]),
        )
        return hist.model_copy(update={"first": first})
