"""Verbatim excerpt of the reference trainer's ``src/grokking/data.py`` and ``data_verify.py``: the split.

``make_dataset`` builds every ``(a, b)`` pair, permutes them with a seeded CPU ``torch.Generator``
and verifies both halves. Only the mod-p addition path is reached: the config view
(``core/task.py``) fixes ``operation="add"``, so the parity, two-hop, add-mul and S5 branches,
whose helpers are not carried, never run. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from cgeval.core.errors import DataContractError

if TYPE_CHECKING:
    from cgeval.core.source_types import ParityDataset
    from cgeval.core.source_types import SplitTaskConfig as TaskConfig


# >>> source src/grokking/data.py:12-29 @1db9f078
@dataclass(frozen=True)
class ModularArithmeticDataset:
    """Modular arithmetic dataset with operand pairs and labels.

    Attributes:
        inputs: Operand pairs plus equals token [n, 3], long dtype.
        labels: Operation results modulo the group size, long dtype.
        n: Number of samples.
        modulus: Group size (modulus for Z_p or group order for non-cyclic).
        operation: Operation name ("add", "subtract", "multiply", or "s5_compose").
    """

    inputs: torch.Tensor  # [n, 3] long — [a, b, equals_token]
    labels: torch.Tensor  # [n]    long — (a op b) mod p
    n: int
    modulus: int
    operation: str

# <<< source

# >>> source src/grokking/data.py:119-206 @1db9f078
def _digits(x: int, base: int, width: int) -> list[int]:
    """Most-significant-first base-`base` digits of x, zero-padded to `width`."""
    return [(x // base**i) % base for i in reversed(range(width))]


def _token_rows(cfg: TaskConfig, pairs: list[tuple[int, int]]) -> list[list[int]]:
    """[a, b, =] with = token group_size; digit_add spells a and b in digits, = token DIGIT_BASE."""
    if cfg.operation != "digit_add":
        return [[a, b, cfg.group_size] for a, b in pairs]
    base, width = cfg.DIGIT_BASE, cfg.DIGIT_WIDTH
    return [[*_digits(a, base, width), *_digits(b, base, width), base] for a, b in pairs]


def _labels(cfg: TaskConfig, pairs: list[tuple[int, int]]) -> list[int]:
    g = cfg.group_size
    if cfg.operation in ("add", "digit_add"):
        return [(a + b) % g for a, b in pairs]
    if cfg.operation == "subtract":
        return [(a - b) % g for a, b in pairs]
    if cfg.operation == "multiply":
        return [(a * b) % g for a, b in pairs]
    if cfg.operation == "s5_compose":
        elems = s5_elements()
        index = {p: i for i, p in enumerate(elems)}
        return [s5_compose_index(a, b, elems, index) for a, b in pairs]
    raise ValueError(f"Unsupported operation: {cfg.operation!r}")


def make_dataset(
    cfg: TaskConfig,
) -> tuple[ModularArithmeticDataset, ModularArithmeticDataset] | tuple[ParityDataset, ParityDataset]:
    """Create and shuffle train/test dataset for the configured operation.

    Args:
        cfg: Task configuration specifying operation and split.

    Returns:
        Tuple of (train_dataset, test_dataset) — either modular arithmetic or parity.

    Raises:
        ValueError: If operation is unsupported.
        DataContractError: If dataset verification fails.
    """
    if cfg.operation == "parity":
        return make_parity_dataset(cfg)
    if cfg.operation == "two_hop":
        return _make_two_hop_dataset(cfg)
    if cfg.operation == "add_mul":
        return _make_add_mul_dataset(cfg)
    # group_size: modulus for Z_p tasks, 120 for s5_compose, B**W for digit_add.
    g = cfg.group_size
    pairs = [(a, b) for a in range(g) for b in range(g)]
    inputs_full = torch.tensor(_token_rows(cfg, pairs), dtype=torch.long)
    labels_full = torch.tensor(_labels(cfg, pairs), dtype=torch.long)
    if cfg.random_labels:  # random-label control; own generator so the split perm is unchanged
        label_gen = torch.Generator().manual_seed(cfg.data_seed)
        labels_full = torch.randint(0, g, (len(pairs),), generator=label_gen)

    assert cfg.n_total == len(pairs), f"n_total ({cfg.n_total}) != g*g ({len(pairs)}) for group_size={g}"

    gen = torch.Generator()
    gen.manual_seed(cfg.data_seed)
    perm = torch.randperm(cfg.n_total, generator=gen)
    inputs_full = inputs_full[perm]
    labels_full = labels_full[perm]

    split = cfg.n_train
    # The dataclass field is named `modulus` for historical reasons; for
    # s5_compose it holds the group order (120) so verify_dataset's
    # equals-token and label-range checks apply unchanged.
    train = ModularArithmeticDataset(
        inputs=inputs_full[:split],
        labels=labels_full[:split],
        n=split,
        modulus=g,
        operation=cfg.operation,
    )
    test = ModularArithmeticDataset(
        inputs=inputs_full[split:],
        labels=labels_full[split:],
        n=cfg.n_total - split,
        modulus=g,
        operation=cfg.operation,
    )

    verify_dataset(train)
    verify_dataset(test)
    return train, test
# <<< source

# >>> source src/grokking/data_verify.py:46-80 @1db9f078
def verify_dataset(ds: ModularArithmeticDataset) -> None:
    """Verify consistency and correctness of a modular arithmetic dataset.

    Args:
        ds: Dataset to verify.

    Raises:
        DataContractError: If shapes, dtypes, or label ranges fail.
    """
    is_digit = ds.operation == "digit_add"
    n_ctx = 2 * TaskConfig.DIGIT_WIDTH + 1 if is_digit else 3
    equals_token = TaskConfig.DIGIT_BASE if is_digit else ds.modulus
    if ds.inputs.shape != (ds.n, n_ctx):
        raise DataContractError(f"inputs shape {ds.inputs.shape} != ({ds.n}, {n_ctx})")
    if ds.labels.shape != (ds.n,):
        raise DataContractError(f"labels shape {ds.labels.shape} != ({ds.n},)")
    if ds.inputs.dtype != torch.long:
        raise DataContractError(f"inputs dtype {ds.inputs.dtype} != torch.long")
    if ds.labels.dtype != torch.long:
        raise DataContractError(f"labels dtype {ds.labels.dtype} != torch.long")
    if ds.operation == "two_hop":
        _verify_two_hop(ds)
        return
    if ds.operation == "add_mul":  # one equals token per op: g .. g + len(MIX_OPS) - 1
        eq = ds.inputs[:, -1]
        if not ((eq >= ds.modulus) & (eq < ds.modulus + len(TaskConfig.MIX_OPS))).all():
            raise DataContractError(f"add_mul equals tokens must lie in [{ds.modulus}, +{len(TaskConfig.MIX_OPS)})")
    elif not (ds.inputs[:, -1] == equals_token).all():
        raise DataContractError(f"equals token column must all equal {equals_token}")
    if not ((ds.labels >= 0) & (ds.labels < ds.modulus)).all():
        raise DataContractError(f"labels must be in [0, {ds.modulus})")
    if is_digit:
        _verify_digit_add(ds)


# <<< source
