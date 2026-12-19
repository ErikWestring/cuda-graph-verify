"""The kill matrix as a shipped artefact: ``results/kill_matrix.json`` and the README table.

``demo-canary`` writes the JSON; the README block between the markers is rendered from it, and
``tests/unit/test_kill_matrix.py`` fails when either is stale or a planted bug is not caught
where ``PlantedBug.expected_first_red`` says it must be.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from cgeval.app.canary import CanaryResult

__all__ = [
    "README_BEGIN",
    "README_END",
    "matrix_to_json",
    "render_readme_block",
    "replace_readme_block",
    "write_kill_matrix",
]

README_BEGIN = "<!-- kill-matrix:begin -->"
README_END = "<!-- kill-matrix:end -->"
_SCHEMA = "kill_matrix/1"


def _row(result: CanaryResult) -> dict[str, str | None]:
    expected = result.expected.name
    return {
        "bug": result.bug.value,
        "expected_first_red": expected,
        "status": result.status.value,
        "detail": result.detail,
    }


def matrix_to_json(matrix: Sequence[CanaryResult]) -> str:
    """The matrix as stable, sorted-key JSON (one row per planted bug, in enum order)."""
    payload = {"schema": _SCHEMA, "rows": [_row(r) for r in matrix]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_readme_block(matrix_json: str) -> str:
    """The marked README table, rendered from the JSON text alone."""
    payload: dict[str, object] = json.loads(matrix_json)
    if payload.get("schema") != _SCHEMA:
        raise ValueError(f"kill matrix schema {payload.get('schema')!r}, expected {_SCHEMA!r}")
    rows = cast("list[dict[str, str | None]]", payload["rows"])
    lines = [
        README_BEGIN,
        "| bug, broken in on purpose | check that grades it | status |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        lines.append(f"| `{row['bug']}` | {row['expected_first_red']} | {row['status']} |")
    lines.append(README_END)
    return "\n".join(lines)


def replace_readme_block(readme: str, block: str) -> str:
    """``readme`` with the text between the markers (inclusive) replaced by ``block``."""
    start, end = readme.find(README_BEGIN), readme.find(README_END)
    if start < 0 or end < start:
        raise ValueError(f"README lacks the {README_BEGIN} / {README_END} markers")
    return readme[:start] + block + readme[end + len(README_END) :]


def write_kill_matrix(
    matrix: Sequence[CanaryResult], json_path: Path, readme_path: Path | None = None
) -> None:
    """Write the JSON; with ``readme_path`` also refresh the README table from it."""
    text = matrix_to_json(matrix)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    _ = json_path.write_text(text)
    if readme_path is None:
        return
    readme = readme_path.read_text()
    _ = readme_path.write_text(replace_readme_block(readme, render_readme_block(text)))
