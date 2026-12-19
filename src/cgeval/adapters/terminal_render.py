"""Terminal output of a run: lights per verdict, the parity-check list, the summary and exit line.

rich draws colour only on a TTY and never when ``NO_COLOR`` is set; elsewhere the same text is
printed plain, so a pipe or a CI log reads the same words (PASS, FAIL, not run).
"""

import sys
from typing import TextIO

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdict_view import Light, light_of, overall_light, parity_rows, summary_line
from cgeval.core.verdicts import Verdict

__all__ = ["make_console", "render_live_line", "render_summary"]

_STYLE = {
    Light.GREEN: "bold green",
    Light.RED: "bold red",
    Light.GREY: "dim",
}
_PLAIN_WIDTH = 120


def make_console(stream: TextIO | None = None) -> Console:
    """A console on ``stream`` (stdout by default); colour only on a TTY without NO_COLOR."""
    out = sys.stdout if stream is None else stream
    console = Console(file=out, highlight=False)
    if not console.is_terminal:
        console.width = _PLAIN_WIDTH
    return console


def _lit(verdict: Verdict) -> Text:
    light = light_of(verdict)
    return Text(f"● {light.label}", style=_STYLE[light])


def _grid(results: ResultsV2) -> Table:
    lanes = list(dict.fromkeys(v.backend.value for v in results.verdicts if v.backend))
    table = Table(box=box.SIMPLE_HEAD, title="Stage verdicts", title_justify="left")
    table.add_column("stage")
    for lane in lanes:
        table.add_column(lane)
    by_cell = {(v.stage, v.backend.value if v.backend else None): v for v in results.verdicts}
    for stage in sorted({v.stage for v in results.verdicts}):
        cells = [
            _lit(by_cell[(stage, lane)].verdict) if (stage, lane) in by_cell else Text("-")
            for lane in lanes
        ]
        run_level = by_cell.get((stage, None))
        if run_level is not None:
            cells = [_lit(run_level.verdict)] + [Text("") for _ in lanes[1:]] if lanes else []
        table.add_row(stage.name, *cells)
    return table


def _parity_table(results: ResultsV2) -> Table:
    table = Table(box=box.SIMPLE_HEAD, title="Parity checks", title_justify="left")
    for name in ("check", "mode", "measured", "limit"):
        table.add_column(name, justify="left" if name in ("check", "mode") else "right")
    table.add_column("result")
    for r in parity_rows(results):
        table.add_row(
            r.check, r.mode, r.measured, r.limit, Text(f"● {r.light.label}", _STYLE[r.light])
        )
    return table


def render_live_line(
    console: Console, stage: str, lane: str, verdict: Verdict, compared: str
) -> None:
    """One progress line as a stage finishes."""
    console.print(f"{stage:<18} {lane:<10}", _lit(verdict), f" {compared}", sep="")


def render_summary(console: Console, results: ResultsV2) -> int:
    """Print grid, parity list, summary and exit line; return the exit code."""
    console.print(_grid(results))
    if parity_rows(results):
        console.print(_parity_table(results))
    code = 0 if results.is_green else 1
    console.print(Text(summary_line(results), style=_STYLE[overall_light(results)]))
    console.print(
        f"exit status {code} ({'no trainer is red' if code == 0 else 'see FAIL rows above'})"
    )
    return code
