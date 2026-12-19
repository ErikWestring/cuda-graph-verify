"""S3: do runs of the same arithmetic key agree bit for bit?

The lane is compared bit for bit with its own rerun, so a nondeterministic backend fails even when
a partner exists, and with every other backend that declares the same ``ArithmeticKey`` (for
example ``cudagraph`` against its variants). A backend of a different key is listed as not owing
parity; S4 compares it within a margin. Each comparison is a ``ParityCell`` of the bit-parity
matrix. The verdict value is the worst ULP distance over the owed cells, the pass threshold is 0.
The zero-sync window is checked by ``tests/contract/test_no_host_sync.py``.
"""

import time
from collections.abc import Sequence

from cgeval.app.eval_train import TrainContext
from cgeval.app.stages._lanes import excused_roles
from cgeval.app.stages.leakage_view import lane_leakage
from cgeval.core.ports import BackendName, BitwisePair, MemorySink, RunResult, TrainerBackend
from cgeval.core.verdicts import BitCheck, ParityCell, Stage, StageVerdict, Verdict

__all__ = ["run_s3"]


def _check(subject: RunResult, other: TrainerBackend, seeds: tuple[int, ...]) -> BitCheck:
    """Train ``other`` once on ``seeds`` and compare it with ``subject`` part by part."""
    parts = BitwisePair.of(subject, other.train(seeds, MemorySink())).compare_parts()
    firsts = (p.first for p in (parts.metrics, parts.weights, parts.optimizer) if p.first)
    first = next(firsts, None)
    return BitCheck(
        metrics_max_ulp=parts.metrics.max_ulp,
        weights_max_ulp=parts.weights.max_ulp,
        optimizer_max_ulp=parts.optimizer.max_ulp,
        first_difference=f"step {first.step} in {first.tensor}" if first else None,
    )


def _cells(ctx: TrainContext, lane: BackendName, subject: RunResult) -> list[ParityCell]:
    """The lane's matrix row: its own rerun first, then every other backend."""
    seeds = subject.seeds
    key = ctx.backends[lane].capabilities().arithmetic
    others = [b for name, b in ctx.backends.items() if name is not lane]
    return [
        ParityCell(trainer=lane, against=lane, check=_check(subject, ctx.backends[lane], seeds)),
        *(
            ParityCell(
                trainer=lane,
                against=b.name,
                check=_check(subject, b, seeds) if b.capabilities().arithmetic == key else None,
            )
            for b in others
        ),
    ]


def _summary(lane: BackendName, cells: Sequence[ParityCell]) -> str:
    owed = [c for c in cells if c.check is not None]
    names = ", ".join("own rerun" if c.is_rerun else c.against.value for c in owed)
    worst = max(owed, key=lambda c: c.check.max_ulp if c.check else 0)
    text = f"{lane.value} vs {names}: max ULP {worst.check.max_ulp if worst.check else 0}"
    if worst.check and worst.check.first_difference:
        partner = "own rerun" if worst.is_rerun else worst.against.value
        text += f"; first difference vs {partner} at {worst.check.first_difference}"
    return text


def _blamed(ctx: TrainContext, lane: BackendName, cells: Sequence[ParityCell]) -> list[ParityCell]:
    """The owed cells that count against ``lane``: its rerun and every partner not excused."""
    excused = excused_roles(ctx, lane)
    return [
        c
        for c in cells
        if c.check and (c.is_rerun or ctx.backends[c.against].capabilities().role not in excused)
    ]


def _excused_note(names: Sequence[str]) -> str:
    if not names:
        return ""
    return f"; differs but not blamed on this trainer (see partner role): {', '.join(names)}"


def run_s3(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
    """Worst ULP distance between the lane and its own rerun and each same-key partner."""
    (lane,) = lanes
    started = time.monotonic()
    seeds = tuple(ctx.seeds.probe)
    subject = ctx.backends[lane].train(seeds, MemorySink())
    cells = _cells(ctx, lane, subject)
    blamed = _blamed(ctx, lane, cells)
    worst = max(c.check.max_ulp for c in blamed if c.check)
    other = [c.against.value for c in cells if c not in blamed and c.check and c.check.max_ulp]
    leak = lane_leakage(ctx.backends[lane], subject, seeds)
    coupled = leak.verdict == "FAIL"
    leakage = f"leakage {leak.verdict} {leak.observed or ''}".rstrip()
    return [
        StageVerdict(
            stage=Stage.S3_BIT_EXACT,
            backend=lane,
            verdict=Verdict.PASS if worst == 0 and not coupled else Verdict.FAIL,
            measured={"max_ulp": float(worst), "lane_coupling": float(coupled)},
            thresholds={"max_ulp": 0.0, "lane_coupling": 0.0},
            reason=f"{_summary(lane, blamed)}{_excused_note(other)}; {leakage}",
            duration_s=time.monotonic() - started,
            parity_cells=tuple(cells),
        )
    ]
