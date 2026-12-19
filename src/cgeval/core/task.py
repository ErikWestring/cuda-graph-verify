"""The mod-p addition dataset and its seeded train/test split: the source's ``make_dataset``.

``make_dataset`` and ``verify_dataset`` are ``_src_data``, code-identical to the reference trainer,
so every backend trains on the split the source trains on (a ``torch.randperm`` from a seeded CPU
generator; ``n_train`` floors ``p * p * train_fraction``). ``_SplitView`` carries the source
``TaskConfig`` fields those functions read, fixed to the addition task.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from torch import Tensor

from cgeval.core._src_data import (
    ModularArithmeticDataset,
    make_dataset,
)
from cgeval.core.errors import DataContractError, SpecError

__all__ = ["DEFAULT_MOD_ADD_P", "FOURIER_PRESET_P", "Split", "TaskName", "TaskSpec", "make_split"]

FOURIER_PRESET_P = 113
DEFAULT_MOD_ADD_P = 97
_SMALLEST_PRIME = 2


class TaskName(Enum):
    """The tasks a run can name: the Fourier preset, and addition mod a chosen prime."""

    MOD_ADD_113 = "mod_add_113"
    MOD_ADD = "mod_add"


def _is_prime(n: int) -> bool:
    return n >= _SMALLEST_PRIME and all(n % d for d in range(_SMALLEST_PRIME, int(n**0.5) + 1))


@dataclass(frozen=True)
class TaskSpec:
    """A task and its modulus; the value a run names, so results and the report carry it."""

    name: TaskName
    p: int

    def __post_init__(self) -> None:
        """Raise ``SpecError`` unless ``p`` is prime, and 113 for the Fourier preset."""
        if not _is_prime(self.p):
            raise SpecError(f"p must be prime, got {self.p}")
        if self.name is TaskName.MOD_ADD_113 and self.p != FOURIER_PRESET_P:
            raise SpecError(f"{self.name.name} has p = {FOURIER_PRESET_P}, got {self.p}")

    @property
    def has_fourier_readout(self) -> bool:
        """The embedding's Fourier endpoint applies to the preset only."""
        return self.name is TaskName.MOD_ADD_113


@dataclass(frozen=True)
class _SplitView:
    """The ``TaskConfig`` fields ``make_dataset`` reads, for ``(a + b) mod p``."""

    group_size: int
    train_fraction: float
    data_seed: int
    operation: Literal["add"] = "add"
    random_labels: bool = False

    @property
    def n_total(self) -> int:
        """Every ``(a, b)`` pair."""
        return self.group_size**2

    @property
    def n_train(self) -> int:
        """The source's train size: the floor of ``n_total * train_fraction``."""
        return int(self.n_total * self.train_fraction)


@dataclass(frozen=True)
class Split:
    """Train and test tokens ``[a, b, p]`` ``(n, 3)`` and labels ``(n,)``, int64 on the CPU."""

    train_inputs: Tensor
    train_labels: Tensor
    test_inputs: Tensor
    test_labels: Tensor


def make_split(p: int, train_fraction: float, seed: int) -> Split:
    """Return the source's seeded split of all ``p * p`` pairs; labels are ``(a + b) % p``.

    Raises:
        SpecError: if ``p < 2`` or ``train_fraction`` leaves either side empty.
    """
    view = _SplitView(group_size=p, train_fraction=train_fraction, data_seed=seed)
    if p < _SMALLEST_PRIME:
        raise SpecError(f"p must be at least {_SMALLEST_PRIME}, got {p}")
    if not 0 < view.n_train < view.n_total:
        raise SpecError(f"train_fraction {train_fraction} leaves an empty split for p={p}")
    train, test = make_dataset(view)
    expected = ModularArithmeticDataset
    if not (isinstance(train, expected) and isinstance(test, expected)):
        raise DataContractError("make_dataset did not return two modular-arithmetic datasets")
    return Split(train.inputs, train.labels, test.inputs, test.labels)
