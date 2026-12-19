"""The slice of statsmodels.stats.multitest this repo calls."""

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]

def multipletests(pvals: _F64, *, method: str) -> tuple[NDArray[np.bool_], _F64, float, float]: ...
