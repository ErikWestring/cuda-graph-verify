"""The validation figures are drawn from stored results, and bad input is refused."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from render_validation import parse_pairs, render

_REPORT = """## S4 pair matrix, err/bound

| | cpu | gpu |
| --- | --- | --- |
| cpu | - | 0.36 |
| gpu | 0.36 | - |
"""

_MEASURED: dict[int, dict[str, float]] = {
    0: {"problems": 0},
    1: {"cpu_rerun_max_ulp": 0},
    2: {"worst_measured_over_margin": 0.4},
    3: {"max_ulp": 0},
    4: {"worst_err_over_bound": 0.5},
}


def _results(path: Path, stages: dict[int, dict[str, float]]) -> Path:
    rows = [
        {"stage": s, "backend": "cpu", "verdict": "pass", "measured": m} for s, m in stages.items()
    ]
    path.write_text(json.dumps({"verdicts": rows}))
    return path


def test_parse_pairs_reads_lanes_and_blanks_the_diagonal() -> None:
    assert parse_pairs(_REPORT) == (["cpu", "gpu"], [[None, 0.36], [0.36, None]])


def test_parse_pairs_refuses_a_report_without_the_table() -> None:
    with pytest.raises(ValueError, match="pair matrix"):
        parse_pairs("# empty")


def test_render_writes_one_figure_per_check(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text(_REPORT)

    render(_results(tmp_path / "results.json", _MEASURED), report, tmp_path / "img")

    assert len(list((tmp_path / "img").glob("*.svg"))) == 6


def test_render_refuses_results_missing_a_stage(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text(_REPORT)
    results = _results(tmp_path / "results.json", {0: {"problems": 0}})

    with pytest.raises(ValueError, match="S1"):
        render(results, report, tmp_path / "img")
