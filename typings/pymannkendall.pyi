"""The slice of pymannkendall this repo calls (the package ships no stubs)."""

import numpy as np
from numpy.typing import NDArray

class _MkResult:
    slope: float
    p: float
    Tau: float

def hamed_rao_modification_test(x: NDArray[np.float64]) -> _MkResult: ...
