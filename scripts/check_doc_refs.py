"""Check that what the docs name exists: RTM test names and the paths in ADR Confirmation commands.

Exit 1 with one line per broken reference, so a rename of a test or a file cannot leave a document
pointing at nothing.
"""

import ast
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_TEST_NAME = re.compile(r"\btest_[A-Za-z0-9_]+")
_TEST_PATH = re.compile(r"\btests/[A-Za-z0-9_/]+\.py")


def _defined_tests() -> set[str]:
    names: set[str] = set()
    for path in (_ROOT / "tests").rglob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names.update(n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    return names


def _rtm_problems(ts: Path, known: set[str]) -> list[str]:
    rows = [ln for ln in ts.read_text(encoding="utf-8").splitlines() if ln.startswith("| AC-")]
    cited = [(ln, name) for ln in rows for name in _TEST_NAME.findall(ln)]
    return [f"{ts.name}: {name} is not a test" for _, name in cited if name not in known]


def _confirmation_problems(adr: Path) -> list[str]:
    text = adr.read_text(encoding="utf-8")
    _, _, tail = text.partition("## Confirmation")
    return [
        f"{adr.name}: {rel} does not exist"
        for rel in _TEST_PATH.findall(tail)
        if not (_ROOT / rel).is_file()
    ]


def main() -> int:
    """Return 1 when any document names a test or a file that does not exist."""
    known = _defined_tests()
    problems: list[str] = []
    for ts in sorted((_ROOT / "docs" / "tests").glob("TS-*.md")):
        problems.extend(_rtm_problems(ts, known))
    for adr in sorted((_ROOT / "docs" / "decisions").glob("ADR-*.md")):
        problems.extend(_confirmation_problems(adr))
    for line in problems:
        print(line, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
