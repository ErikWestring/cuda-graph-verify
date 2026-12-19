"""The slice of statsmodels this repo calls (the package ships no stubs)."""

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]

class RegressionResults:
    params: _F64
    pvalues: _F64

class OLS:
    def __init__(self, endog: _F64, exog: _F64) -> None: ...
    def fit(self, *, cov_type: str, cov_kwds: dict[str, int]) -> RegressionResults: ...

def add_constant(data: _F64) -> _F64: ...
