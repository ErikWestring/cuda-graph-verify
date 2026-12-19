"""The kill matrix is a shipped artefact and a gate: kill_matrix.json and the README table."""

import json
import re
from pathlib import Path

import pytest
import torch

from cgeval.app.canary import CanaryResult, CanaryStatus, run_all_canaries
from cgeval.app.kill_matrix import (
    README_BEGIN,
    README_END,
    matrix_to_json,
    render_readme_block,
    replace_readme_block,
    write_kill_matrix,
)
from cgeval.core.planted_bugs import PlantedBug
from cgeval.core.spec import RunSpec
from cgeval.core.verdicts import Stage

_ROOT = Path(__file__).resolve().parents[2]
# The matrix trains the Nanda model (about 4 s on one CPU core); the default 5 s leaves no room.
pytestmark = pytest.mark.timeout(30)

_JSON = _ROOT / "results" / "kill_matrix.json"
_README = _ROOT / "README.md"
# Every grading stage must have a planted bug of its own.
# S6 is not a grading stage: a training run is described and judged by hand (ADR-0021).
_STAGES_WITHOUT_A_BUG: set[Stage] = set()
_GRADING_STAGES = {s for s in Stage if Stage.S1_AA_CALIBRATE <= s <= Stage.S4_ONE_STEP_FP64}


@pytest.fixture(scope="module")
def matrix(short_spec: RunSpec) -> list[CanaryResult]:
    """One fresh CPU run of every canary, shared by the module (it trains the Nanda model)."""
    return run_all_canaries(short_spec)


@pytest.fixture(scope="module")
def fresh_json(matrix: list[CanaryResult]) -> str:
    return matrix_to_json(matrix)


def test_every_runnable_bug_is_killed_at_its_expected_stage(matrix: list[CanaryResult]) -> None:
    assert [r.bug for r in matrix] == list(PlantedBug)
    wrong = [r.bug.name for r in matrix if r.status is CanaryStatus.SURVIVED]
    assert not wrong, wrong


def test_every_grading_stage_catches_at_least_one_bug() -> None:
    caught = {bug.expected_first_red for bug in PlantedBug}
    assert _GRADING_STAGES - caught == _STAGES_WITHOUT_A_BUG


def _unmeasured(row: dict[str, str]) -> dict[str, str]:
    """The row with the numbers in its detail masked: they move with the machine and the margins."""
    return row | {"detail": re.sub(r"\d+(\.\d+)?", "N", row["detail"])}


def test_shipped_json_matches_a_fresh_run(fresh_json: str) -> None:
    """Every row a CPU run can produce matches; the GPU rows are NOT_RUN here, KILLED shipped."""
    shipped = {r["bug"]: r for r in json.loads(_JSON.read_text())["rows"]}
    fresh = {r["bug"]: r for r in json.loads(fresh_json)["rows"]}
    assert shipped.keys() == fresh.keys()
    for bug, row in fresh.items():
        if row["status"] != "not_run":
            assert _unmeasured(shipped[bug]) == _unmeasured(row), (
                "run `uv run cgeval demo-canary` and commit"
            )
        elif shipped[bug]["status"] != "not_run":
            assert shipped[bug]["expected_first_red"] == row["expected_first_red"]


def test_readme_table_is_rendered_from_the_shipped_json() -> None:
    readme = _README.read_text()
    expected = replace_readme_block(readme, render_readme_block(_JSON.read_text()))
    assert readme == expected, "run `uv run cgeval demo-canary` and commit"


@pytest.mark.gpu
@pytest.mark.timeout(120)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_gpu_canaries_are_killed_and_shipped_as_killed(short_spec: RunSpec) -> None:
    matrix = run_all_canaries(short_spec, gpu=True)
    shipped = {r["bug"]: r["status"] for r in json.loads(_JSON.read_text())["rows"]}
    assert {r.bug.value: r.status.value for r in matrix} == shipped


def test_json_lists_every_bug_once_in_enum_order(fresh_json: str) -> None:
    rows = json.loads(fresh_json)["rows"]
    assert [row["bug"] for row in rows] == [bug.value for bug in PlantedBug]


def test_replace_readme_block_needs_both_markers() -> None:
    with pytest.raises(ValueError, match="markers"):
        replace_readme_block("no markers here", f"{README_BEGIN}\n{README_END}")


def test_replace_readme_block_refuses_markers_in_the_wrong_order() -> None:
    with pytest.raises(ValueError, match="markers"):
        replace_readme_block(f"{README_END}\n{README_BEGIN}", "x")


def test_replace_readme_block_keeps_the_text_around_the_markers() -> None:
    readme = f"head\n{README_BEGIN}\nold\n{README_END}\ntail\n"
    block = f"{README_BEGIN}\nnew\n{README_END}"
    assert replace_readme_block(readme, block) == f"head\n{block}\ntail\n"


def test_a_matrix_of_another_schema_version_is_refused() -> None:
    with pytest.raises(ValueError, match="schema"):
        render_readme_block(json.dumps({"schema": "not-this-one", "rows": []}))


def test_write_kill_matrix_writes_the_json_and_refreshes_only_the_marked_table(
    tmp_path: Path, fresh_json: str, matrix: list[CanaryResult]
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_BEGIN}\nOLDTABLE\n{README_END}\noutro\n")
    out = tmp_path / "nested" / "kill_matrix.json"
    write_kill_matrix(matrix, out, readme)
    assert out.read_text() == fresh_json
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n") and "OLDTABLE" not in text


def test_without_a_readme_path_only_the_json_is_written(
    matrix: list[CanaryResult], tmp_path: Path
) -> None:
    write_kill_matrix(matrix, tmp_path / "out" / "kill_matrix.json")
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["kill_matrix.json"]
