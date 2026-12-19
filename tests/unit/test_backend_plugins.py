from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from cgeval.app import registry
from cgeval.app.registry import (
    ENTRY_POINT_GROUP,
    backend_sources,
    build_backend,
    implemented_backends,
    register_backend,
)
from cgeval.cli.main import app
from cgeval.core.errors import DuplicateBackendError, UnknownBackendError
from cgeval.core.ports import BackendName, TrainerBackend
from cgeval.core.spec import RunSpec


def _toy_factory(name: BackendName, spec: RunSpec, split_seed: int) -> TrainerBackend:
    raise NotImplementedError(f"toy backend {name.value} is never built in these tests")


@pytest.fixture(autouse=True)
def _restore_registry() -> Iterator[None]:
    backends, sources = dict(registry._BACKENDS), dict(registry._SOURCES)
    yield
    registry._BACKENDS.clear()
    registry._BACKENDS.update(backends)
    registry._SOURCES.clear()
    registry._SOURCES.update(sources)


def test_a_registered_backend_is_listed_and_built_by_its_factory() -> None:
    lane = register_backend("my_trainer", _toy_factory)
    assert lane in implemented_backends()
    assert backend_sources()[lane] == "registered"
    with pytest.raises(NotImplementedError, match="my_trainer"):
        build_backend(lane, registry_spec(), 0)


def test_a_duplicate_name_is_refused_loudly() -> None:
    register_backend("my_trainer", _toy_factory)
    with pytest.raises(DuplicateBackendError, match="already registered"):
        register_backend("my_trainer", _toy_factory)
    with pytest.raises(DuplicateBackendError, match="builtin"):
        register_backend("cudagraph", _toy_factory)


@pytest.mark.parametrize("bad", ["", "My-Trainer", "1abc", "has space", "UPPER"])
def test_a_malformed_name_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="must match"):
        register_backend(bad, _toy_factory)


def test_an_unknown_name_lists_builtin_and_plugin_backends() -> None:
    register_backend("my_trainer", _toy_factory)
    with pytest.raises(UnknownBackendError) as err:
        build_backend(BackendName("not_registered"), registry_spec(), 0)
    assert "cudagraph" in str(err.value)
    assert "my_trainer" in str(err.value)


@dataclass(frozen=True)
class _FakeEntryPoint:
    name: str

    def load(self) -> registry.BackendFactory:
        return _toy_factory


def test_entry_point_backends_are_discovered_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_entry_points(*, group: str) -> list[_FakeEntryPoint]:
        seen.append(group)
        return [_FakeEntryPoint("plugged_in")]

    monkeypatch.setattr(registry, "entry_points", fake_entry_points)
    registry._discover.cache_clear()
    lane = BackendName("plugged_in")
    assert backend_sources()[lane] == "entry point"
    backend_sources()
    assert seen == [ENTRY_POINT_GROUP]


def test_the_backends_command_lists_the_builtin_trainers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert app(["backends"]) == 0
    out = capsys.readouterr().out
    assert "cudagraph" in out
    assert "vectorized" in out


def registry_spec() -> RunSpec:
    from cgeval.app.api import NANDA_SPEC

    return NANDA_SPEC
