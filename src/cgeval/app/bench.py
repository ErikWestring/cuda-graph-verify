"""run_rounds: paired timing rounds in a seeded random lane order.

Each round trains every timed lane once, plus the baseline a second time (the A/A arm that shows
the noise floor). The lane order is shuffled every round with the ``perf_order`` seed so drift in
GPU clocks does not line up with one lane. A timing is the ``wall_s`` a backend reports minus its
``setup_s``: graph capture is paid once per run and does not grow with the step count, so the
speedup is measured on stepping alone. Before the timed rounds every backend trains ``n_warmup``
untimed times, so the CUDA context, library handles and kernel caches are warm for whichever arm
the first round draws first. With a clock probe, the GPU is sampled right after every timed run,
and a run that shows a throttle reason marks its backend as throttled.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cgeval.core.perf import ClockProbe
from cgeval.core.ports import BackendName, MemorySink, TrainerBackend

__all__ = ["AA_ARM", "RoundPlan", "Rounds", "run_rounds"]

AA_ARM = "aa"

type _F64 = NDArray[np.float64]


@dataclass(frozen=True)
class RoundPlan:
    """What every round trains, how many rounds run and the seed that shuffles their order.

    ``n_warmup`` is the number of untimed runs of every backend before the first round.
    """

    seeds: tuple[int, ...]
    n_rounds: int
    order_seed: int
    n_warmup: int = 1

    def __post_init__(self) -> None:
        """Refuse a plan with no rounds, a negative warm-up count or no seeds."""
        if self.n_rounds < 1:
            raise ValueError(f"n_rounds must be positive, got {self.n_rounds}")
        if self.n_warmup < 0:
            raise ValueError(f"n_warmup must not be negative, got {self.n_warmup}")
        if not self.seeds:
            raise ValueError("a round plan needs at least one seed")


@dataclass(frozen=True)
class Rounds:
    """Seconds per round for each lane and the baseline's A/A arm, plus the throttled backends.

    ``timed`` leaves the graph capture out; ``end_to_end`` is the whole ``wall_s`` of each run, and
    ``aa_end_to_end`` is the A/A arm's whole ``wall_s``: the noise floor of the end-to-end headline.
    """

    timed: dict[BackendName, _F64]
    aa: _F64
    throttled: frozenset[BackendName]
    end_to_end: dict[BackendName, _F64]
    aa_end_to_end: _F64


def run_rounds(
    backends: Mapping[BackendName, TrainerBackend],
    lanes: Sequence[BackendName],
    baseline: BackendName,
    plan: RoundPlan,
    clocks: ClockProbe | None = None,
) -> Rounds:
    """Time every lane and the baseline's second (A/A) run over the plan's rounds."""
    rng = np.random.default_rng(plan.order_seed)
    arms: list[tuple[str, BackendName]] = [(n.value, n) for n in lanes] + [(AA_ARM, baseline)]
    seconds: dict[str, list[float]] = {label: [] for label, _ in arms}
    whole: dict[str, list[float]] = {label: [] for label, _ in arms}
    throttled: set[BackendName] = set()
    for _ in range(plan.n_warmup):
        for name in dict.fromkeys(name for _, name in arms):
            _ = backends[name].train(plan.seeds, MemorySink())
    for _ in range(plan.n_rounds):
        for i in rng.permutation(len(arms)):
            label, name = arms[int(i)]
            run = backends[name].train(plan.seeds, MemorySink())
            seconds[label].append(run.wall_s - run.setup_s)
            whole[label].append(run.wall_s)
            if clocks is not None and clocks.sample().reasons:
                throttled.add(name)
    timed = {n: np.asarray(seconds[n.value], dtype=np.float64) for n in lanes}
    end_to_end = {n: np.asarray(whole[n.value], dtype=np.float64) for n in lanes}
    aa = np.asarray(seconds[AA_ARM], dtype=np.float64)
    aa_whole = np.asarray(whole[AA_ARM], dtype=np.float64)
    return Rounds(timed, aa, frozenset(throttled), end_to_end, aa_whole)
