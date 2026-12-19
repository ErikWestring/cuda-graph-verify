"""``cgeval check-backend``: run the contract kit on a backend named by lane or ``module:Class``."""

import contextlib
import io
import json
from collections.abc import Sequence

from cgeval.app.registry import BACKENDS, backend_sources
from cgeval.app.trainer_bench import resolve_trainer
from cgeval.contract import Outcome, RequirementResult, check_backend
from cgeval.core.arithmetic import Device
from cgeval.core.errors import UsageError
from cgeval.core.ports import BackendName, TrainerBackend
from cgeval.core.spec import RunSpec

__all__ = ["format_json", "format_lines", "run_check"]


def run_check(ref: str, device: Device, only: Sequence[str] = ()) -> list[RequirementResult]:
    """Resolve ``ref`` to a registered backend and run the kit on it.

    Raises ``UsageError`` for a bad ``module:Class``, an unknown lane or an unknown requirement id.
    """
    name = resolve_trainer(ref)
    if name not in backend_sources():
        known = ", ".join(n.value for n in backend_sources())
        raise UsageError(f"backend {ref!r} is not registered; known: {known}")
    factory = BACKENDS[name]

    def build(_name: BackendName, spec: RunSpec, split_seed: int) -> TrainerBackend:
        return factory(name, spec, split_seed)  # a lane factory wants its own lane name

    with contextlib.redirect_stdout(io.StringIO()):  # torch prints "Moving model to device"
        return check_backend(build, device=device, only=only)


def format_lines(results: Sequence[RequirementResult]) -> list[str]:
    """One line per requirement: ``R3 PASS|FAIL text`` and the reason when it failed."""
    lines: list[str] = []
    for r in results:
        verdict = "PASS" if r.outcome is Outcome.MET else "FAIL"
        lines.append(f"{r.id} {verdict} {r.text}" + (f": {r.reason}" if r.reason else ""))
    return lines


def format_json(results: Sequence[RequirementResult]) -> str:
    """The results as a JSON list, for CI."""
    rows = [
        {"id": r.id, "text": r.text, "outcome": r.outcome.value, "reason": r.reason}
        for r in results
    ]
    return json.dumps(rows, indent=2)
