"""RunRecord: append-only verdicts and artefacts of one run.

The stages share state only through this object. Append-only keeps the S6 margin hash immutable:
re-adding an artefact key raises instead of overwriting it.
"""

from enum import Enum

from pydantic import BaseModel

from cgeval.core.errors import CgevalError
from cgeval.core.ports import BackendName
from cgeval.core.verdicts import Stage, StageVerdict

__all__ = ["ArtefactKey", "RecordError", "RunRecord"]


class ArtefactKey(Enum):
    """The artefacts a stage may publish for later stages and the report."""

    ENV = "env"
    CALIBRATION = "calibration"
    OP_CHECKS = "op_checks"
    THROUGHPUT = "throughput"
    RESULTS = "results"


class RecordError(CgevalError):
    """An append-only rule was broken, or an artefact was read before a stage wrote it."""


class RunRecord:
    """Verdicts in the order added, and artefacts by key."""

    def __init__(self) -> None:
        """Start empty."""
        self._verdicts: list[StageVerdict] = []
        self._artefacts: dict[ArtefactKey, BaseModel] = {}
        self._lane_artefacts: dict[ArtefactKey, dict[BackendName, BaseModel]] = {}

    @property
    def verdicts(self) -> tuple[StageVerdict, ...]:
        """Every verdict added so far, oldest first."""
        return tuple(self._verdicts)

    def add(self, verdict: StageVerdict) -> None:
        """Append one verdict."""
        self._verdicts.append(verdict)

    def put(self, key: ArtefactKey, value: BaseModel) -> None:
        """Store an artefact; ``RecordError`` if the key is already taken."""
        if key in self._artefacts:
            raise RecordError(f"artefact {key.value!r} is already recorded and cannot change")
        self._artefacts[key] = value

    def get[M: BaseModel](self, key: ArtefactKey, kind: type[M]) -> M:
        """The artefact under ``key`` as ``kind``; ``RecordError`` if absent or of another type."""
        value = self._artefacts.get(key)
        if value is None:
            raise RecordError(f"artefact {key.value!r} has not been recorded yet")
        if not isinstance(value, kind):
            raise RecordError(
                f"artefact {key.value!r} is a {type(value).__name__}, not {kind.__name__}"
            )
        return value

    def put_lane(self, key: ArtefactKey, backend: BackendName, value: BaseModel) -> None:
        """Store one lane's artefact under ``key``; ``RecordError`` if that lane already has one."""
        lanes = self._lane_artefacts.setdefault(key, {})
        if backend in lanes:
            raise RecordError(f"artefact {key.value!r} of {backend.value} is already recorded")
        lanes[backend] = value

    def lane_artefacts[M: BaseModel](self, key: ArtefactKey, kind: type[M]) -> dict[BackendName, M]:
        """Every lane's artefact under ``key`` as ``kind``, in the order the lanes were stored."""
        found = self._lane_artefacts.get(key, {})
        for backend, value in found.items():
            if not isinstance(value, kind):
                raise RecordError(
                    f"artefact {key.value!r} of {backend.value} is a {type(value).__name__}, "
                    f"not {kind.__name__}"
                )
        return {backend: value for backend, value in found.items() if isinstance(value, kind)}

    def has(self, key: ArtefactKey) -> bool:
        """Whether a stage has published ``key``."""
        return key in self._artefacts

    def verdicts_for(
        self, backend: BackendName | None, stage: Stage | None = None
    ) -> tuple[StageVerdict, ...]:
        """Verdicts of one backend (``None`` for run-level rows), optionally of one stage."""
        return tuple(
            v
            for v in self._verdicts
            if v.backend is backend and (stage is None or v.stage is stage)
        )
