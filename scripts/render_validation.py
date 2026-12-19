"""Draw the figures of docs/validation/ from the committed results.

Run: ``uv run python scripts/render_validation.py`` (matplotlib is in the dev group).
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

__all__ = ["Verdict", "load_verdicts", "parse_pairs", "render"]

_ROOT = Path(__file__).resolve().parent.parent
_PASS, _FAIL, _SKIP = "#2e9e5b", "#d64545", "#a8a8a8"
_COLOURS = {"pass": _PASS, "fail": _FAIL, "not_applicable": _SKIP}
_PAIR_HEADING = "## S4 pair matrix"


@dataclass(frozen=True)
class Verdict:
    """One stage result of one lane, as stored in results.json."""

    stage: int
    lane: str
    status: str
    measured: dict[str, float]


def load_verdicts(path: Path) -> list[Verdict]:
    """Read the verdicts of a results.json; a missing field raises KeyError."""
    rows = json.loads(path.read_text())["verdicts"]
    return [
        Verdict(int(r["stage"]), r.get("backend") or "whole run", r["verdict"], r["measured"] or {})
        for r in rows
    ]


def parse_pairs(report: str) -> tuple[list[str], list[list[float | None]]]:
    """Lane names and the err/bound grid of the pair table in a matrix report."""
    if _PAIR_HEADING not in report:
        raise ValueError(f"no '{_PAIR_HEADING}' section in the matrix report")
    section = report.split(_PAIR_HEADING, 1)[1]
    rows = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("|")]
    lanes = [cell.strip() for cell in rows[0][1:]]
    grid: list[list[float | None]] = []
    for row in rows[2 : 2 + len(lanes)]:
        found = [re.search(r"\d+(\.\d+)?", cell) for cell in row[1:]]
        grid.append([float(m.group()) if m else None for m in found])
    return lanes, grid


def _of_stage(verdicts: Sequence[Verdict], stage: int) -> list[Verdict]:
    chosen = [v for v in verdicts if v.stage == stage]
    if not chosen:
        raise ValueError(f"results hold no verdict for stage S{stage}")
    return chosen


def _tiles(verdicts: Sequence[Verdict], key: str, unit: str) -> Figure:
    fig, ax = plt.subplots(figsize=(1.7 * max(len(verdicts), 2), 1.1))
    for i, v in enumerate(verdicts):
        ax.add_patch(plt.Rectangle((i, 0), 0.94, 1, color=_COLOURS[v.status]))
        value = f"{v.measured[key]:g} {unit}" if v.status != "not_applicable" else "skipped"
        ax.text(i + 0.47, 0.5, f"{v.lane}\n{value}", ha="center", va="center", color="white")
    ax.set_xlim(0, max(len(verdicts), 2))
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig


def _bars(verdicts: Sequence[Verdict], key: str, label: str) -> Figure:
    graded = [v for v in verdicts if v.status != "not_applicable"]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(graded) + 0.9))
    values = [v.measured[key] for v in graded]
    ax.barh([v.lane for v in graded], values, color=[_COLOURS[v.status] for v in graded])
    for i, value in enumerate(values):
        ax.text(value + 0.01, i, f"{value:.2f}", va="center", fontsize=8)
    ax.axvline(1.0, color=_FAIL, linestyle="--")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"{label} (fails above 1)")
    ax.invert_yaxis()
    return fig


def _pairs(lanes: Sequence[str], grid: Sequence[Sequence[float | None]]) -> Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            colour = _SKIP if value is None else _PASS if value <= 1.0 else _FAIL
            ax.add_patch(plt.Rectangle((x, y), 0.95, 0.92, color=colour))
            text = "-" if value is None else f"{value:g}"
            ax.text(x + 0.47, y + 0.46, text, ha="center", va="center", color="white")
    ax.set_xticks([i + 0.47 for i in range(len(lanes))], lanes, fontsize=8)
    ax.set_yticks([i + 0.46 for i in range(len(lanes))], lanes, fontsize=8)
    ax.set_xlim(0, len(lanes))
    ax.set_ylim(len(lanes), 0)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return fig


def render(results: Path, matrix_report: Path, out_dir: Path) -> None:
    """Write one SVG per check into ``out_dir``."""
    verdicts = load_verdicts(results)
    figures = {
        "s0_preflight": _tiles(_of_stage(verdicts, 0), "problems", "problems"),
        "s1_cpu_rerun": _tiles(_of_stage(verdicts, 1), "cpu_rerun_max_ulp", "ULP"),
        "s2_per_op": _bars(_of_stage(verdicts, 2), "worst_measured_over_margin", "error / margin"),
        "s3_bit_exact": _tiles(_of_stage(verdicts, 3), "max_ulp", "ULP"),
        "s4_one_step": _bars(_of_stage(verdicts, 4), "worst_err_over_bound", "error / bound"),
        "s4_pairs": _pairs(*parse_pairs(matrix_report.read_text())),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        path = out_dir / f"{name}.svg"
        fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    render(
        _ROOT / "results" / "nanda-113" / "results.json",
        _ROOT / "results" / "s4_pair_matrix" / "report.md",
        _ROOT / "docs" / "validation" / "img",
    )
