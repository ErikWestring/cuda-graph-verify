"""The reader's view of a run: a light per verdict, the parity-check list and the summary line."""

from dataclasses import dataclass
from enum import Enum

from cgeval.core.numerics.margins import OpKind, OpOutcome
from cgeval.core.ports import BackendName
from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdicts import StageVerdict, Verdict

__all__ = ["Light", "ParityRow", "light_of", "overall_light", "parity_rows", "summary_line"]


class Light(Enum):
    """Green, red or grey: the one-glance reading of a stage verdict."""

    GREEN = ("🟢", "PASS")
    RED = ("🔴", "FAIL")
    GREY = ("⚪", "not run")

    @property
    def mark(self) -> str:
        """The coloured dot used in markdown."""
        return self.value[0]

    @property
    def label(self) -> str:
        """PASS, FAIL or not run."""
        return self.value[1]


_LIGHTS = {
    Verdict.PASS: Light.GREEN,
    Verdict.FAIL: Light.RED,
    Verdict.SKIPPED_UPSTREAM_RED: Light.GREY,
    Verdict.NOT_APPLICABLE: Light.GREY,
}


def light_of(verdict: Verdict) -> Light:
    """The light of one verdict; every verdict has one."""
    return _LIGHTS[verdict]


@dataclass(frozen=True)
class ParityRow:
    """One check that ran (or did not): where, how strict, what was measured, the result."""

    check: str
    mode: str  # "bit-exact" (limit 0) or "limit"
    measured: str
    limit: str
    light: Light


def _mode(limit: float) -> str:
    return "bit-exact" if limit == 0.0 else "limit"


def _op_rows(results: ResultsV2) -> list[ParityRow]:
    rows: list[ParityRow] = []
    for device in results.op_checks:
        for c in device.checks:
            light = Light.GREEN if c.outcome is OpOutcome.WITHIN else Light.RED
            mode = "bit-exact" if c.kind is OpKind.EXACT else "limit"
            rows.append(
                ParityRow(
                    f"S2 {device.device} {c.op}",
                    mode,
                    f"{c.measured_max_rel:.3g}",
                    f"{c.margin_rel:.3g}",
                    light,
                )
            )
    return rows


def _threshold_light(measured: float | None, limit: float, stage: Light) -> Light:
    """A row is judged on its own number; a stage that did not run stays grey."""
    if stage is Light.GREY:
        return Light.GREY
    return Light.GREEN if measured is not None and measured <= limit else Light.RED


def _verdict_rows(v: StageVerdict, lane: BackendName) -> list[ParityRow]:
    stage = light_of(v.verdict)
    where = f"{v.stage.name.split('_')[0]} {lane.value}"
    rows: list[ParityRow] = []
    for key, limit in v.thresholds.items():
        measured = v.measured.get(key)
        shown = "-" if measured is None else f"{measured:.3g}"
        light = _threshold_light(measured, limit, stage)
        rows.append(ParityRow(f"{where} {key}", _mode(limit), shown, f"{limit:.3g}", light))
    # a failure that no number explains gets its own row, so it is never hidden
    unexplained = stage is Light.RED and all(r.light is not Light.RED for r in rows)
    if not rows or unexplained:
        rows.append(ParityRow(where, "-", "-", "-", stage))
    return rows


def _lane_rows(results: ResultsV2) -> list[ParityRow]:
    verdicts = [(v, v.backend) for v in results.verdicts if v.backend is not None]
    return [row for v, lane in verdicts for row in _verdict_rows(v, lane)]


def parity_rows(results: ResultsV2) -> tuple[ParityRow, ...]:
    """Every parity check of the run, op checks first, then each lane stage's thresholds."""
    return (*_op_rows(results), *_lane_rows(results))


def overall_light(results: ResultsV2) -> Light:
    """Red when any verdict failed, else green."""
    lights = {light_of(v.verdict) for v in results.verdicts}
    return Light.RED if Light.RED in lights else Light.GREEN


def summary_line(results: ResultsV2) -> str:
    """One line: the overall light and the count of stage verdicts per light."""
    lights = [light_of(v.verdict) for v in results.verdicts]
    counts = ", ".join(f"{lights.count(li)} {li.label}" for li in Light if lights.count(li))
    overall = overall_light(results)
    return f"{overall.mark} {overall.label}: {counts or 'no verdicts'}"
