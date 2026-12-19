"""The arithmetic a backend performs, as a hashable key.

Two backends with the same ``ArithmeticKey`` run the same kernels in the same order, so their
results are compared bit for bit. Different keys are compared by a derived margin, never bitwise.
"""

from dataclasses import dataclass
from enum import Enum

__all__ = ["ArithmeticKey", "Device", "Impl", "MatmulPrecision"]


class Impl(Enum):
    """One member per distinct arithmetic implementation."""

    ORACLE = "oracle"
    ORACLE_GRAPH_CAPTURE = "oracle_graph_capture"
    FASTMATH = "fastmath"
    ORACLE_FUSED_ADAMW = "oracle_fused_adamw"
    INDUCTOR_MAX_AUTOTUNE = "inductor_max_autotune"
    INDUCTOR_REDUCE_OVERHEAD = "inductor_reduce_overhead"


class Device(Enum):
    """Where the arithmetic runs."""

    CPU = "cpu"
    CUDA = "cuda"


class MatmulPrecision(Enum):
    """The torch float32 matmul precision setting."""

    FP32 = "highest"
    TF32 = "high"


@dataclass(frozen=True)
class ArithmeticKey:
    """Equality of two keys is the claim 'same kernels in the same order'."""

    impl: Impl
    device: Device
    matmul: MatmulPrecision
