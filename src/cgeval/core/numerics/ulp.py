"""ULP distance between float32 arrays, and the histogram that serialises it as evidence."""

from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from cgeval.core.errors import MarginInputError

__all__ = ["FirstDifference", "UlpHistogram", "ulp_distance"]

_SIGN_MASK = 0x7FFFFFFF


class FirstDifference(BaseModel):
    """Where two runs first differ: the step, the tensor name, the index and the distance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int
    tensor: str
    index: tuple[int, ...]
    ulp: int


class UlpHistogram(BaseModel):
    """Element counts by ULP distance: ``counts`` maps a distance to how many elements have it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_elements: int = Field(ge=0)
    max_ulp: int
    counts: dict[int, Annotated[int, Field(ge=0)]]
    first: FirstDifference | None

    @classmethod
    def from_arrays(
        cls, left: NDArray[np.float32], right: NDArray[np.float32], *, step: int, tensor: str
    ) -> "UlpHistogram":
        """Build the histogram for two same-shape arrays; ``first`` is the first nonzero element."""
        dist = ulp_distance(left, right)
        values, counts = np.unique(dist, return_counts=True)
        nonzero = np.flatnonzero(dist.ravel())
        first = None
        if nonzero.size:
            coords: tuple[np.intp, ...] = np.unravel_index(int(nonzero[0]), dist.shape)
            index = tuple(int(c) for c in coords)
            first = FirstDifference(
                step=step, tensor=tensor, index=index, ulp=int(dist.ravel()[nonzero[0]])
            )
        return cls(
            n_elements=int(dist.size),
            max_ulp=int(values[-1]) if values.size else 0,
            counts={int(v): int(c) for v, c in zip(values, counts, strict=True)},
            first=first,
        )

    @property
    def is_bitwise_equal(self) -> bool:
        """True when every element has distance 0."""
        return self.max_ulp == 0


def _ordered(x: NDArray[np.float32]) -> NDArray[np.int64]:
    """Map float32 bit patterns to integers that increase with the float value; +0 and -0 agree."""
    bits = np.ascontiguousarray(x).view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(bits & _SIGN_MASK), bits)


def ulp_distance(left: NDArray[np.float32], right: NDArray[np.float32]) -> NDArray[np.int64]:
    """Return the element-wise ULP distance between two float32 arrays of the same shape.

    Raises:
        MarginInputError: on a shape mismatch, a non-float32 dtype or any non-finite element.
    """
    if left.shape != right.shape:
        raise MarginInputError(f"shape mismatch: {left.shape} vs {right.shape}")
    if left.dtype != np.float32 or right.dtype != np.float32:
        raise MarginInputError(f"expected float32, got {left.dtype} and {right.dtype}")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise MarginInputError("non-finite element in a ULP comparison")
    return np.abs(_ordered(left) - _ordered(right))
