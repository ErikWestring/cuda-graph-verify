"""The run's values and their invariants: model, optimizer, run and seed plan.

Precision (TF32) is deliberately not a field here: it belongs to the backend's arithmetic key, so
'TF32 in a correctness stage' cannot be written.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import IntEnum

from cgeval.core._src_thresholds import CANARY_LANE
from cgeval.core.errors import SeedPlanError, SpecError

__all__ = ["Depth", "ModelSpec", "OptimSpec", "RunSpec", "SeedPlan"]


class Depth(IntEnum):
    """Block count of the no-norm model; the value is the source config's ``n_layers``.

    A third depth is unrepresentable: deeper models are out of scope.
    """

    ONE = 1
    TWO = 2


@dataclass(frozen=True)
class ModelSpec:
    """The mod-p transformer's dimensions; one block unless ``depth`` says otherwise."""

    p: int
    d_model: int
    n_heads: int
    d_mlp: int
    n_ctx: int = 3
    depth: Depth = Depth.ONE

    def __post_init__(self) -> None:
        """Raise ``SpecError`` unless every dimension is positive and heads divide d_model."""
        for name in ("p", "d_model", "n_heads", "d_mlp", "n_ctx"):
            if getattr(self, name) < 1:
                raise SpecError(f"{name} must be positive, got {getattr(self, name)}")
        if self.d_model % self.n_heads:
            raise SpecError(f"d_model {self.d_model} is not divisible by n_heads {self.n_heads}")

    @property
    def d_head(self) -> int:
        """The per-head width, d_model / n_heads."""
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class OptimSpec:
    """AdamW hyper-parameters, one value shared by every arithmetic."""

    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    # The source's weight-decay spike: x this many times the decay from MEMORIZED until
    # GROKKED + 500 steps. 1.0 is off, the plain AdamW every certification runs.
    wd_spike_multiplier: float = 1.0

    def __post_init__(self) -> None:
        """Raise ``SpecError`` on a non-positive lr or eps, or a beta outside [0, 1)."""
        if self.lr <= 0 or self.eps <= 0 or self.weight_decay < 0:
            raise SpecError(f"invalid optimizer values: {self}")
        if self.wd_spike_multiplier < 1.0:
            raise SpecError(f"wd_spike_multiplier must be >= 1, got {self.wd_spike_multiplier}")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise SpecError(f"betas must be in [0, 1): {self.beta1}, {self.beta2}")


@dataclass(frozen=True)
class RunSpec:
    """The identity every result carries."""

    model: ModelSpec
    optim: OptimSpec
    train_fraction: float
    n_steps: int
    metrics_every_steps: int
    flush_every_steps: int
    n_seeds: int = 16  # seeds per role (training, probe, canary); see ``SeedPlan.of``

    def __post_init__(self) -> None:
        """Raise ``SpecError`` on an empty split, a zero cadence or a misaligned flush."""
        if self.n_seeds <= CANARY_LANE:
            raise SpecError(
                f"n_seeds must exceed the S3 canary trainer {CANARY_LANE}, got {self.n_seeds}"
            )
        if not 0.0 < self.train_fraction < 1.0:
            raise SpecError(f"train_fraction must be in (0, 1), got {self.train_fraction}")
        if min(self.n_steps, self.metrics_every_steps, self.flush_every_steps) < 1:
            raise SpecError(f"steps and cadences must be positive: {self}")
        if self.flush_every_steps % self.metrics_every_steps:
            raise SpecError(
                f"flush_every_steps {self.flush_every_steps} is not a multiple of "
                + f"metrics_every_steps {self.metrics_every_steps}"
            )

    def digest(self) -> str:
        """Return the sha256 of the canonical JSON of this spec."""
        fields = asdict(self)
        if self.optim.wd_spike_multiplier == 1.0:  # off: keep the digest of every earlier result
            del fields["optim"]["wd_spike_multiplier"]
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class SeedPlan:
    """Seeds named by role and disjoint by construction.

    The source's ``CANONICAL_SEEDS`` has 10 values; the eval needs 16 per role and three roles that
    never overlap, so the roles use plain ranges. Trainers are compared on the same seeds, so the
    values themselves do not matter, only that they are shared and disjoint.
    """

    training: range = field(default_factory=lambda: range(0, 16))
    probe: range = field(default_factory=lambda: range(100, 116))
    canary: range = field(default_factory=lambda: range(200, 216))
    split: int = 500
    perf_order: int = 300
    bootstrap: int = 400

    @classmethod
    def of(cls, n_seeds: int) -> "SeedPlan":
        """The plan with ``n_seeds`` seeds in each of the training, probe and canary roles."""
        return cls(
            training=range(0, n_seeds),
            probe=range(100, 100 + n_seeds),
            canary=range(200, 200 + n_seeds),
        )

    def __post_init__(self) -> None:
        """Raise ``SeedPlanError`` if a role is empty or two roles share a seed."""
        roles: dict[str, set[int]] = {
            "training": set(self.training),
            "probe": set(self.probe),
            "canary": set(self.canary),
            "split": {self.split},
            "perf_order": {self.perf_order},
            "bootstrap": {self.bootstrap},
        }
        for name, seeds in roles.items():
            if not seeds:
                raise SeedPlanError(f"seed role {name} is empty")
        names = list(roles)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                shared = roles[a] & roles[b]
                if shared:
                    raise SeedPlanError(f"roles {a} and {b} share seeds {sorted(shared)}")
