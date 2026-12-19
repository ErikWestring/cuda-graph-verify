"""Pick lanes by what they declare (role, device), never by their name."""

from cgeval.app.eval_train import TrainContext
from cgeval.core.arithmetic import Device
from cgeval.core.errors import CgevalError
from cgeval.core.ports import BackendName, Role

__all__ = ["comparator", "excused_roles", "reference_on", "require_reference_on"]


def excused_roles(ctx: TrainContext, lane: BackendName) -> frozenset[Role]:
    """Partner roles whose disagreement is not blamed on ``lane``.

    A characterised partner is only measured. A reference is not blamed for differing from a
    trainer under test, which fails from its own side.
    """
    if ctx.backends[lane].capabilities().role is Role.REFERENCE:
        return frozenset({Role.CHARACTERISED, Role.UNDER_TEST})
    return frozenset({Role.CHARACTERISED})


def reference_on(ctx: TrainContext, device: Device) -> BackendName | None:
    """The first lane that is a REFERENCE running on ``device``, or None."""
    for name, backend in ctx.backends.items():
        caps = backend.capabilities()
        if caps.role is Role.REFERENCE and caps.arithmetic.device is device:
            return name
    return None


def require_reference_on(ctx: TrainContext, device: Device) -> BackendName:
    """Like ``reference_on``, but a missing reference is a contract error."""
    name = reference_on(ctx, device)
    if name is None:
        raise CgevalError(
            f"this stage needs a reference trainer on {device.value}; none is registered"
        )
    return name


def comparator(ctx: TrainContext) -> BackendName | None:
    """The first COMPARATOR lane (a second reference timed beside the baseline), or None."""
    for name, backend in ctx.backends.items():
        if backend.capabilities().role is Role.COMPARATOR:
            return name
    return None
