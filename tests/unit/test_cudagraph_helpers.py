"""The CPU-checkable guards of the CUDA-graph backend: its column map and its model type check."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast

import pytest

from cgeval.adapters._src_capture import GraphState
from cgeval.adapters.backends import cudagraph
from cgeval.core.errors import BackendError


@pytest.fixture
def fresh_columns() -> Iterator[None]:
    """``source_columns`` is cached; a patched source must not leak into other tests."""
    cudagraph.source_columns.cache_clear()
    yield
    cudagraph.source_columns.cache_clear()


@pytest.mark.usefixtures("fresh_columns")
def test_a_source_row_missing_a_metric_column_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cudagraph, "SOURCE_FIELDS", ("loss",))
    with pytest.raises(BackendError, match="has no column in the source row"):
        _ = cudagraph.source_columns()


def test_a_captured_model_that_is_not_hooked_is_rejected() -> None:
    state = cast(GraphState, SimpleNamespace(model=object()))
    with pytest.raises(BackendError, match="not HookedTransformer"):
        _ = cudagraph._hooked(state)
