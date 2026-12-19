"""Audit the README numbers: regenerate the kill-matrix block and count line from results/kill_matrix.json.

Exit 1 with one line per drift, so a README number cannot disagree with the committed results.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_BLOCK = re.compile(r"<!-- kill-matrix:begin -->\n(.*?)<!-- kill-matrix:end -->", re.DOTALL)
_COUNT = re.compile(
    r"<!-- source: README kill-matrix block below / results/kill_matrix.json: (.*?) -->"
)


def _render_block(rows: list[dict[str, str]]) -> str:
    lines = ["| bug, broken in on purpose | check that grades it | status |", "| --- | --- | --- |"]
    lines += [f"| `{r['bug']}` | {r['expected_first_red']} | {r['status']} |" for r in rows]
    return "\n".join(lines) + "\n"


def _render_count(rows: list[dict[str, str]]) -> str:
    counts = Counter(r["status"] for r in rows)
    return ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))


def audit(readme: Path, matrix: Path) -> list[str]:
    rows = json.loads(matrix.read_text(encoding="utf-8"))["rows"]
    text = readme.read_text(encoding="utf-8")
    block, count = _BLOCK.search(text), _COUNT.search(text)
    if block is None or count is None:
        return [f"{readme.name}: kill-matrix block or source comment is missing"]
    problems: list[str] = []
    if block.group(1) != _render_block(rows):
        problems.append(f"{readme.name}: kill-matrix block differs from {matrix.name}")
    if count.group(1) != _render_count(rows):
        problems.append(f"{readme.name}: count '{count.group(1)}' != '{_render_count(rows)}'")
    return problems


if __name__ == "__main__":
    found = audit(_ROOT / "README.md", _ROOT / "results" / "kill_matrix.json")
    print("\n".join(found))
    sys.exit(1 if found else 0)
