"""Report rendering: the markdown tables of one run."""

from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdict_view import light_of, parity_rows, summary_line
from cgeval.core.verdicts import Stage, Verdict

__all__ = ["render_markdown"]


def _lit(verdict: Verdict) -> str:
    light = light_of(verdict)
    return f"{light.mark} {light.label}"


def _cell(results: ResultsV2, stage: Stage, lane: str) -> str:
    for v in results.verdicts:
        if v.stage is stage and v.backend is not None and v.backend.value == lane:
            return _lit(v.verdict)
    return "-"


def _parity_table(results: ResultsV2) -> list[str]:
    """Every parity check: where it ran, bit-exact or limit, measured against limit, the light."""
    rows = parity_rows(results)
    if not rows:
        return []
    lines = [
        "",
        "## Parity checks",
        "",
        "| check | mode | measured | limit | result |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.check} | {r.mode} | {r.measured} | {r.limit} | {r.light.mark} {r.light.label} |"
        )
    return lines


def _parity_matrix(results: ResultsV2) -> list[str]:
    """FR-9: every trainer against its own rerun and each other backend, part by part."""
    cells = [c for v in results.verdicts for c in v.parity_cells]
    if not cells:
        return []
    lines = [
        "",
        "## Bit-parity matrix",
        "",
        "| trainer | against | metrics | final weights | optimizer state | result |",
        "|---|---|---|---|---|---|",
    ]
    for c in cells:
        against = "own rerun" if c.is_rerun else c.against.value
        if c.check is None:
            lines.append(
                f"| {c.trainer.value} | {against} | - | - | - | not owed (different arithmetic) |"
            )
            continue
        k = c.check
        result = _lit(Verdict.PASS if k.max_ulp == 0 else Verdict.FAIL)
        if k.first_difference:
            result += f", first difference at {k.first_difference}"
        ulps = f"{k.metrics_max_ulp} ULP | {k.weights_max_ulp} ULP | {k.optimizer_max_ulp} ULP"
        lines.append(f"| {c.trainer.value} | {against} | {ulps} | {result} |")
    return lines


def _run_level_rows(results: ResultsV2) -> list[str]:
    """The global stages (S0, S1, S8): one row each with its verdict and reason."""
    rows = [v for v in results.verdicts if v.backend is None]
    if not rows:
        return []
    lines = ["## Run-level stages", "", "| stage | verdict | reason |", "|---|---|---|"]
    for v in sorted(rows, key=lambda r: r.stage):
        reason = v.reason.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {v.stage.name} | {_lit(v.verdict)} | {reason} |")
    return [*lines, ""]


def render_markdown(results: ResultsV2) -> str:
    """A deterministic markdown report: same results, same bytes."""
    lanes = list(dict.fromkeys(v.backend.value for v in results.verdicts if v.backend))
    stages = sorted({v.stage for v in results.verdicts if v.backend is not None})
    lines = [
        "# cgeval run",
        "",
        f"**{summary_line(results)}**",
        "",
        f"Spec digest `{results.spec_digest[:12]}`.",
        "",
        *_run_level_rows(results),
        "| stage | " + " | ".join(lanes) + " |",
        "|---|" + "---|" * len(lanes),
    ]
    for stage in stages:
        cells = " | ".join(_cell(results, stage, lane) for lane in lanes)
        lines.append(f"| {stage.name} | {cells} |")
    lines += _parity_table(results)
    lines += _parity_matrix(results)
    return "\n".join(lines) + "\n"
