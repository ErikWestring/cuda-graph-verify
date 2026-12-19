"""The certificate a speedup needs: a certify run's S1-S4 verdicts for both timed trainers.

A red or missing stage means no number, and the message names the stage (ADR-0007).
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from cgeval.adapters.config import load_config
from cgeval.core.errors import CgevalError
from cgeval.core.ports import BackendName
from cgeval.core.spec import RunSpec
from cgeval.core.verdicts import Stage, Verdict

__all__ = ["certified_digest", "require_certified"]

_REQUIRED_STAGES = (
    Stage.S1_AA_CALIBRATE,
    Stage.S2_PER_OP,
    Stage.S3_BIT_EXACT,
    Stage.S4_ONE_STEP_FP64,
)
# S0 is the machine check and certifies no trainer.
_LAST_CERTIFYING_STAGE = Stage.S4_ONE_STEP_FP64


class _Verdict(BaseModel):
    stage: Stage
    backend: str | None
    verdict: Verdict


class _Results(BaseModel):
    spec_digest: str
    verdicts: list[_Verdict]


def _load(results_json: Path) -> _Results:
    try:
        return _Results.model_validate_json(results_json.read_bytes())
    except (OSError, ValidationError) as err:
        raise CgevalError(f"{results_json}: not a readable certify result ({err})") from err


def certified_digest(config: Path | None, timed: RunSpec) -> str:
    """The spec digest a certificate must carry to cover the training step ``timed`` runs.

    ``config`` is the certify run's ``--config`` (None: it ran ``timed``). Run length and seed count
    may differ; the model, optimiser and train fraction may not.
    """
    if config is None:
        return timed.digest()
    ran = load_config(config).to_spec()
    same_step = (ran.model, ran.optim, ran.train_fraction) == (
        timed.model,
        timed.optim,
        timed.train_fraction,
    )
    if not same_step:
        raise CgevalError(f"{config}: trains a different model or optimiser; no speedup is quoted")
    return ran.digest()


def require_certified(results_json: Path, names: Sequence[BackendName], spec_digest: str) -> None:
    """Raise unless ``results_json`` holds green S1-S4 verdicts of this spec for every name."""
    results = _load(results_json)
    if results.spec_digest != spec_digest:
        raise CgevalError(
            f"{results_json}: certified for a different spec; no speedup is quoted"
            " (pass --certified-config with that certify run's --config)"
        )
    for name in names:
        own = [
            v
            for v in results.verdicts
            if v.backend in (None, name.value) and v.stage <= _LAST_CERTIFYING_STAGE
        ]
        red = next((v for v in own if not v.verdict.keeps_lane_open), None)
        if red is not None:
            raise CgevalError(
                f"no speedup: {name.value} is {red.verdict.value} at S{red.stage.value}"
            )
        missing = set(_REQUIRED_STAGES) - {v.stage for v in own}
        if missing:
            raise CgevalError(
                f"no speedup: {name.value} has no S{min(missing).value} verdict in {results_json}"
            )
