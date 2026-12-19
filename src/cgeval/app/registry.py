"""BACKENDS table (BackendName → factory) and build_backend: the composition root.

The only module that names concrete backends. Stages ask for a ``BackendName`` and get a
``TrainerBackend``; a lane without a factory is refused loudly rather than substituted.
A user lane joins the table with ``register_backend`` or the ``cgeval.backends`` entry-point
group (entry-point name = lane name, value = the factory).
"""

from collections.abc import Callable
from functools import cache
from importlib.metadata import entry_points
from types import MappingProxyType

from cgeval.adapters.backends.cudagraph import CudaGraphBackend
from cgeval.adapters.backends.eager import EAGER_LANES, EagerBackend
from cgeval.adapters.backends.fp64_reference import Fp64Reference
from cgeval.adapters.backends.vectorized import VectorizedBackend
from cgeval.core.errors import DuplicateBackendError, UnknownBackendError
from cgeval.core.ports import BackendName, CheckpointPolicy, TrainerBackend
from cgeval.core.spec import RunSpec

__all__ = [
    "BACKENDS",
    "ENTRY_POINT_GROUP",
    "backend_sources",
    "build_backend",
    "build_fp64_reference",
    "implemented_backends",
    "register_backend",
]

ENTRY_POINT_GROUP = "cgeval.backends"

type BackendFactory = Callable[[BackendName, RunSpec, int], TrainerBackend]

_BACKENDS: dict[BackendName, BackendFactory] = {
    BackendName.CPU: EagerBackend,
    BackendName.EAGER_GPU: EagerBackend,
    BackendName.EAGER_GPU_TF32: EagerBackend,
    BackendName.CUDAGRAPH: CudaGraphBackend,
    BackendName.CUDAGRAPH_ASYNC: CudaGraphBackend,
    BackendName.CUDAGRAPH_TF32: CudaGraphBackend,
    BackendName.VECTORIZED: VectorizedBackend,
}
_SOURCES: dict[BackendName, str] = dict.fromkeys(_BACKENDS, "builtin")
BACKENDS: MappingProxyType[BackendName, BackendFactory] = MappingProxyType(_BACKENDS)


def register_backend(
    name: str, factory: BackendFactory, *, source: str = "registered"
) -> BackendName:
    """Add a backend.

    Raises ``ValueError`` for a malformed name, ``DuplicateBackendError`` if taken.
    """
    lane = BackendName(name)
    if lane in _BACKENDS:
        raise DuplicateBackendError(f"backend {name!r} is already registered ({_SOURCES[lane]})")
    _BACKENDS[lane] = factory
    _SOURCES[lane] = source
    return lane


@cache
def _discover() -> None:
    """Register every backend in the ``cgeval.backends`` entry-point group, once."""
    for point in entry_points(group=ENTRY_POINT_GROUP):
        register_backend(point.name, point.load(), source="entry point")


def backend_sources() -> dict[BackendName, str]:
    """Where each runnable backend came from: ``builtin``, ``entry point`` or ``registered``."""
    _discover()
    return dict(_SOURCES)


def build_fp64_reference(spec: RunSpec, split_seed: int) -> Fp64Reference:
    """The fp64 step reference the S4 arbiter grades against."""
    return Fp64Reference(spec, split_seed)


def implemented_backends() -> tuple[BackendName, ...]:
    """The lanes this build can run, in ``BackendName`` order."""
    _discover()
    return tuple(name for name in BackendName if name in BACKENDS)


def build_backend(
    name: BackendName,
    spec: RunSpec,
    split_seed: int,
    checkpoint: CheckpointPolicy | None = None,
) -> TrainerBackend:
    """Build the backend for ``name``; the spec and split seed are given once, here.

    ``checkpoint`` makes an eager lane save and resume its seeds; any other lane refuses it.
    Raises ``UnknownBackendError`` for a lane with no factory in this build.
    """
    _discover()
    factory = BACKENDS.get(name)
    if factory is None:
        have = ", ".join(n.value for n in implemented_backends())
        raise UnknownBackendError(f"backend {name.value!r} is not built here; available: {have}")
    if checkpoint is None:
        return factory(name, spec, split_seed)
    if name not in EAGER_LANES:
        raise UnknownBackendError(f"checkpoints are an eager-trainer feature, not {name.value!r}")
    return EagerBackend(name, spec, split_seed, checkpoint)
